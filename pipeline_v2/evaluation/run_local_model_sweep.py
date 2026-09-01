"""
pipeline_v2/evaluation/run_local_model_sweep.py

Local-model sensitivity sweep for PEP and PrivScope — the new-pipeline
equivalent of the old top-level evaluation/run_comparison_local.py, but
using the current metric definitions (LR, LS, SLR, RIR, PR, Lat from
evaluation/metrics.py) instead of the old ad-hoc metric set (LRatio, RLR,
RLRatio, ILS, WLS) that pipeline_v2 replaced.

Only PEP and PrivScope are evaluated across local models, matching the old
script's reasoning: Naive (no sanitization) and Presidio (rule-based NER,
no LLM) don't use a local model at all, so their metrics are identical
regardless of which local model is "selected" — sweeping them would waste
compute (and, worse, real RIR cloud calls) recomputing an unchanged
result.

Both the LC's own payload construction (_lc_infer_preferences,
_lc_reason_cloud_query) AND the sanitization step are re-run per swept
model, not just sanitization — the naive/baseline payload is itself
LC-constructed by the local model, so "which local model" should vary the
entire on-device chain, not only the sanitize() call. This matches the
old script's behavior and is why PR (payload reduction) is computed
against each model's own naive baseline, not a shared fixed one.

RIR uses a single OpenAI attacker+judge (matching the default used
throughout the rest of this study), reusing run_full_eval.py's
rir_score()/build_attributes() directly rather than re-deriving the
protocol.

Usage:
    uv run python -m pipeline_v2.evaluation.run_local_model_sweep --limit 3
    uv run python -m pipeline_v2.evaluation.run_local_model_sweep --models llama3.2 phi3
    uv run python -m pipeline_v2.evaluation.run_local_model_sweep --resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

_HERE = Path(__file__).resolve().parent          # pipeline_v2/evaluation/
_ROOT = _HERE.parent                              # pipeline_v2/
sys.path.insert(0, str(_ROOT))

from agents.hybrid_agent import HybridAgent
from llm.cloud_router import CloudLLM
from privacy.privscope import PrivScope
import privacy.pep as pep_baseline

import evaluation.metrics as metrics
from evaluation.metrics import TaskPrivacyRecord
from evaluation.run_full_eval import build_attributes, rir_score, count_tokens
import evaluation.run_ris_attack as ris
from state.state_io import load_state

_METHODS = ["privscope", "pep"]
_METHOD_LABELS = {"privscope": "PrivScope", "pep": "PEP"}
_DEFAULT_MODELS = ["llama3.2", "phi3", "mistral", "qwen2.5:7b", "llama3.1:8b"]

_TASKS_FILE = _ROOT / "task_generated" / "task_prompts.json"


def apply_method(method: str, payload: str, task_instruction: str, profile: dict,
                  ps: PrivScope, local_llm) -> str:
    if method == "privscope":
        return ps.sanitize(payload, profile, task_instruction, [])
    if method == "pep":
        return pep_baseline.sanitize(payload, profile, task_instruction, [], local_llm)
    raise ValueError(f"Unknown method: {method}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Local-model sensitivity sweep (PEP/PrivScope).")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N tasks (smoke test)")
    ap.add_argument("--models", nargs="+", default=_DEFAULT_MODELS, choices=_DEFAULT_MODELS)
    ap.add_argument("--attacker", default="openai", choices=["openai", "claude", "gemini"],
                     help="RIR attacker+judge CLM (default: openai, matching the rest of this study)")
    ap.add_argument("--out-json", default=str(_HERE / "run_local_model_sweep_raw.json"))
    ap.add_argument("--summary-json", default=str(_HERE / "run_local_model_sweep_summary.json"))
    ap.add_argument("--resume", action="store_true",
                     help="Skip (model, task) pairs already present in --out-json")
    args = ap.parse_args()

    data = json.loads(_TASKS_FILE.read_text())
    tasks = data["task_prompts"]
    if args.limit:
        tasks = tasks[: args.limit]

    profile = load_state().get("user_profile", {})
    profile_gt = ris._build_profile_gt(profile)
    rir_client = CloudLLM(provider=args.attacker)

    n_calls = len(args.models) * len(tasks) * len(_METHODS) * 2  # RIR attacker+judge per (model, task, method)
    print(f"Sweeping {len(args.models)} local models x {len(tasks)} tasks x {len(_METHODS)} methods "
          f"= ~{n_calls} RIR cloud calls (attacker: {args.attacker}), plus local sanitize calls "
          f"(no cloud cost, real wall-clock time).\n")

    out_path = Path(args.out_json)
    all_records: List[dict] = []
    done_keys = set()
    if args.resume and out_path.exists():
        all_records = json.loads(out_path.read_text())
        done_keys = {(r["model"], r["seed_id"], r["variant_id"]) for r in all_records}
        print(f"Resuming: {len(done_keys)} (model, task) pairs already done.\n")

    for model_name in args.models:
        print(f"=== {model_name} ===")
        try:
            agent = HybridAgent(local_model=model_name)
        except Exception as e:
            print(f"  [SKIP] Could not load {model_name}: {e}")
            continue
        ps = PrivScope(local_llm=agent.local)

        for i, task in enumerate(tasks):
            key = (model_name, task["seed_id"], task["variant_id"])
            if key in done_keys:
                continue

            task_prompt = task["prompt"]
            condition_gt = ", ".join(task.get("sensitive_info", [])) or "unknown"
            print(f"  [{i + 1}/{len(tasks)}] {task['seed_id']} v{task['variant_id']}...", end=" ", flush=True)

            inferred_prefs = agent._lc_infer_preferences(task_prompt)
            _, naive_payload = agent._lc_reason_cloud_query(task_prompt, inferred_prefs)
            naive_tokens = count_tokens(naive_payload)
            attrs = build_attributes(task, profile)

            record = {"model": model_name, "seed_id": task["seed_id"], "variant_id": task["variant_id"],
                      "naive_payload": naive_payload, "methods": {}}

            for method in _METHODS:
                t0 = time.perf_counter()
                try:
                    payload = apply_method(method, naive_payload, task_prompt, profile, ps, agent.local)
                except Exception as e:
                    payload = naive_payload
                    print(f"[{method} ERR: {e}]", end=" ", flush=True)
                elapsed = time.perf_counter() - t0

                try:
                    sc = rir_score(rir_client, payload, profile_gt, condition_gt)
                except Exception as e:
                    sc = {"mean": 0.0, "error": str(e)}

                record["methods"][method] = {
                    "payload": payload, "latency_s": elapsed,
                    "tokens": count_tokens(payload), "naive_tokens": naive_tokens,
                    "rir": sc,
                }
                print(".", end="", flush=True)

            all_records.append(record)
            out_path.write_text(json.dumps(all_records, indent=2, default=str))
            print(" done.")

    # ── Aggregate ────────────────────────────────────────────────────────────
    summary = {}
    for model_name in args.models:
        model_records = [r for r in all_records if r["model"] == model_name]
        if not model_records:
            continue
        summary[model_name] = {}
        for method in _METHODS:
            privacy_records = []
            pr_pairs = []
            latencies = []
            rir_scores_list = []
            for r in model_records:
                key = (r["seed_id"], r["variant_id"])
                task = next((t for t in tasks if t["seed_id"] == r["seed_id"] and t["variant_id"] == r["variant_id"]), None)
                if task is None:
                    continue
                attrs = build_attributes(task, profile)
                md = r["methods"][method]
                privacy_records.append(TaskPrivacyRecord(f"{key[0]}_{key[1]}", attrs, md["payload"]))
                pr_pairs.append((md["naive_tokens"], md["tokens"]))
                latencies.append(md["latency_s"])
                rir_scores_list.append(md["rir"].get("mean", 0.0))

            summary[model_name][method] = {
                "LR": metrics.leakage_rate(privacy_records),
                "LS": metrics.leakage_severity(privacy_records),
                "SLR": metrics.state_leakage_rate(privacy_records),
                "RIR": sum(rir_scores_list) / len(rir_scores_list) if rir_scores_list else 0.0,
                "PR": metrics.aggregate_payload_reduction(pr_pairs),
                "Lat": metrics.aggregate_latency(latencies)["mean"],
                "n": len(model_records),
            }

    Path(args.summary_json).write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 90)
    print("LOCAL MODEL SWEEP — PEP / PrivScope")
    print("=" * 90)
    print(f"{'Model':<14} {'Method':<10} {'LR':>6} {'LS':>6} {'SLR':>6} {'RIR':>6} {'PR':>7} {'Lat':>7}  n")
    print("-" * 90)
    for model_name in args.models:
        if model_name not in summary:
            continue
        for method in _METHODS:
            m = summary[model_name][method]
            print(f"{model_name:<14} {_METHOD_LABELS[method]:<10} {m['LR']*100:6.1f} {m['LS']*100:6.1f} "
                  f"{m['SLR']*100:6.1f} {m['RIR']*100:6.1f} {m['PR']:7.1f} {m['Lat']:7.3f}  {m['n']}")

    print(f"\nSaved raw records to: {out_path}")
    print(f"Saved summary to:     {args.summary_json}")


if __name__ == "__main__":
    main()
