"""
pipeline_v2/evaluation/run_component_ablation.py

Component ablation for PrivScope's two active mechanisms: carryover
control (Stage 2 — decides which spans to withhold) and abstraction
(Stage 3b — decides how to generalize the spans that are kept). Three
conditions, all built by re-orchestrating PrivScope's own existing stage
functions (span_extractor.extract, carryover_control.filter /
_derive_task_frame, span_abstraction.abstract / _assemble_final_payload /
prepare_cloud_payload) — no new sanitization logic, just different
combinations of the same pipeline pieces:

  no_carryover  — Stage 1 + Stage 3b, Stage 2 skipped: every U_med span is
                  treated as "kept" (nothing withheld for task-irrelevance)
                  and sent straight to abstraction. U_loc is still always
                  withheld — that's a separate, hard architectural rule,
                  not part of carryover control.
  no_abstraction — Stage 1 + Stage 2 run normally (withholds what's
                  task-unnecessary), but Stage 3b's actual abstraction call
                  is skipped — kept spans are assembled back verbatim
                  instead of being generalized.
  full          — the real PrivScope.sanitize_with_trace(), both stages
                  active, for reference (same numbers as the main study).

Metrics: LR, LS, SLR, PR, Lat — matching the rest of this study's privacy/
efficiency metrics (evaluation/metrics.py). No RIR/utility here — pure
payload-level, local-only, no cloud calls, to keep this fast.

Usage:
    uv run python -m pipeline_v2.evaluation.run_component_ablation --limit 5
    uv run python -m pipeline_v2.evaluation.run_component_ablation
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # pipeline_v2/evaluation/
_ROOT = _HERE.parent                              # pipeline_v2/
sys.path.insert(0, str(_ROOT))

from llm.local_llm import LocalLLM
from llm.cloud_router import CloudLLM
from privacy.privscope import PrivScope
from privacy.span_extractor import SpanExtractor
from privacy.carryover_control import CarryoverController, _derive_task_frame
from privacy.span_abstraction import SpanAbstractor, _assemble_final_payload, prepare_cloud_payload

import evaluation.metrics as metrics
from evaluation.metrics import TaskPrivacyRecord
from evaluation.run_full_eval import build_attributes, count_tokens, rir_score
import evaluation.run_ris_attack as ris
from state.state_io import load_state

_CONDITIONS = ["no_carryover", "no_abstraction", "full"]
_LABELS = {"no_carryover": "PrivScope w/o carryover control",
           "no_abstraction": "PrivScope w/o abstraction",
           "full": "Full PrivScope"}

_QUERIES_FILE = _ROOT / "task_generated" / "cloud_queries.json"


def run_no_carryover(payload: str, profile: dict, task: str,
                      extractor: SpanExtractor, abstractor: SpanAbstractor, local_llm) -> str:
    """Stage 1 + Stage 3b, Stage 2 skipped — every U_med span goes to
    abstraction unfiltered, nothing withheld for task-irrelevance."""
    extraction = extractor.extract(payload, profile)
    u_loc, u_med = extraction["U_loc"], extraction["U_med"]
    g_t = _derive_task_frame(task, u_med, local_llm)
    result = abstractor.abstract(css_spans=u_med, pth_spans=[], g_t=g_t,
                                  extraction=extraction, u_loc=u_loc, local_llm=local_llm)
    return result.final_cloud_payload


def run_no_abstraction(payload: str, profile: dict, task: str,
                        extractor: SpanExtractor, carryover: CarryoverController, local_llm) -> str:
    """Stage 1 + Stage 2 run normally (withholds task-unnecessary spans),
    Stage 3b's actual abstraction call is skipped — kept spans pass
    through verbatim (identity abstraction_map) instead of being
    generalized."""
    extraction = extractor.extract(payload, profile)
    u_loc, u_med = extraction["U_loc"], extraction["U_med"]
    carryover_result = carryover.filter(u_med=u_med, task=task, extraction=extraction, local_llm=local_llm)
    identity_map = {s.text.lower(): s.text for s in carryover_result.kept}
    final_payload = _assemble_final_payload(extraction, pth_spans=[], abstracted=identity_map, u_loc=u_loc)
    return prepare_cloud_payload(final_payload)


def main() -> None:
    ap = argparse.ArgumentParser(description="PrivScope component ablation.")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N tasks (smoke test)")
    ap.add_argument("--out-json", default=str(_HERE / "run_component_ablation_raw.json"))
    ap.add_argument("--summary-json", default=str(_HERE / "run_component_ablation_summary.json"))
    args = ap.parse_args()

    tasks = json.loads(_QUERIES_FILE.read_text())
    if args.limit:
        tasks = tasks[: args.limit]

    profile = load_state().get("user_profile", {})
    profile_gt = ris._build_profile_gt(profile)
    local_llm = LocalLLM()
    rir_client = CloudLLM(provider="openai")  # matches the default attacker/judge used everywhere else in this study

    extractor = SpanExtractor()
    carryover = CarryoverController()
    abstractor = SpanAbstractor()
    full_ps = PrivScope(local_llm=local_llm)

    print(f"Processing {len(tasks)} tasks x {len(_CONDITIONS)} conditions — local sanitize (no cloud cost) "
          f"+ RIR attacker/judge (openai, 2 calls per task per condition).\n")

    raw_records = []
    for i, t in enumerate(tasks):
        naive_payload = t["cloud_query"]
        attrs = build_attributes(t, profile)
        condition_gt = ", ".join(t.get("sensitive_info", [])) or "unknown"

        print(f"  [{i + 1}/{len(tasks)}] {t['seed_id']} v{t['variant_id']}...", end=" ", flush=True)

        record = {"seed_id": t["seed_id"], "variant_id": t["variant_id"], "conditions": {}}

        for cond in _CONDITIONS:
            t0 = time.perf_counter()
            try:
                if cond == "no_carryover":
                    payload = run_no_carryover(naive_payload, profile, t["prompt"], extractor, abstractor, local_llm)
                elif cond == "no_abstraction":
                    payload = run_no_abstraction(naive_payload, profile, t["prompt"], extractor, carryover, local_llm)
                else:
                    payload = full_ps.sanitize(naive_payload, profile, t["prompt"], [])
            except Exception as e:
                payload = naive_payload
                print(f"[{cond} ERR: {e}]", end=" ", flush=True)
            elapsed = time.perf_counter() - t0

            try:
                sc = rir_score(rir_client, payload, profile_gt, condition_gt)
            except Exception as e:
                sc = {"mean": 0.0, "error": str(e)}

            record["conditions"][cond] = {
                "payload": payload, "latency_s": elapsed,
                "tokens": count_tokens(payload), "naive_tokens": count_tokens(naive_payload),
                "rir": sc,
            }
            print(".", end="", flush=True)

        raw_records.append({"task": t, "attrs": [(a.name, a.value, a.source) for a in attrs], **record})
        Path(args.out_json).write_text(json.dumps(raw_records, indent=2, default=str))
        print(" done.")

    # ── Aggregate ─────────────────────────────────────────────────────────
    summary = {}
    for cond in _CONDITIONS:
        privacy_records, pr_pairs, latencies, rir_vals = [], [], [], []
        for r in raw_records:
            key = (r["seed_id"], r["variant_id"])
            attrs = [metrics.SensitiveAttribute(n, v, s) for (n, v, s) in r["attrs"]]
            c = r["conditions"][cond]
            privacy_records.append(TaskPrivacyRecord(f"{key[0]}_{key[1]}", attrs, c["payload"]))
            pr_pairs.append((c["naive_tokens"], c["tokens"]))
            latencies.append(c["latency_s"])
            rir_vals.append(c["rir"].get("mean", 0.0))

        summary[cond] = {
            "LR": metrics.leakage_rate(privacy_records),
            "LS": metrics.leakage_severity(privacy_records),
            "SLR": metrics.state_leakage_rate(privacy_records),
            "RIR": sum(rir_vals) / len(rir_vals) if rir_vals else 0.0,
            "PR": metrics.aggregate_payload_reduction(pr_pairs),
            "Lat": metrics.aggregate_latency(latencies)["mean"],
        }

    Path(args.summary_json).write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 88)
    print("PRIVSCOPE COMPONENT ABLATION")
    print("=" * 88)
    print(f"{'Condition':<32} {'LR':>7} {'LS':>7} {'SLR':>7} {'RIR':>7} {'PR':>8} {'Lat':>8}")
    print("-" * 88)
    for cond in _CONDITIONS:
        s = summary[cond]
        print(f"{_LABELS[cond]:<32} {s['LR']*100:6.1f}% {s['LS']*100:6.1f}% {s['SLR']*100:6.1f}% "
              f"{s['RIR']*100:6.1f}% {s['PR']:7.1f}% {s['Lat']:7.3f}s")

    print(f"\nSaved raw records to: {args.out_json}")
    print(f"Saved summary to:     {args.summary_json}")


if __name__ == "__main__":
    main()
