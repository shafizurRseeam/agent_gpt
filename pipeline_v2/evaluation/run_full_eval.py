"""
pipeline_v2/evaluation/run_full_eval.py

Full privacy + utility + efficiency evaluation over the 100 medical_booking
synthetic tasks, across all four disclosure conditions (naive/"Vanilla",
PrivScope, Presidio, PEP) and all three CLMs (openai/GPT-4o-mini,
claude/Haiku 4.5, gemini/2.5 Flash) — produces exactly the numbers for the
paper's consolidated results table (§eval_metrics).

Reuses, rather than re-derives:
  - apply_method()                         from webarena_shopping/run_webarena_eval.py
  - parse_providers() / _SYSTEM_PROMPT     from smoke_test_search.py
  - RIR attacker/judge protocol            from evaluation/run_ris_attack.py
  - LR/LS/SLR, TSR/CMR (strict+name_only),
    PR, Sanitization Latency                from evaluation/metrics.py

Utility (TSR/CMR) is computed in BOTH match modes ("strict" = name+URL,
the paper's current definition; "name_only" = name only, exploratory) so
you can compare before deciding which becomes the reported definition —
only "strict" numbers go in the paper table; "name_only" is printed
separately.

Privacy ground truth per task = current-sourced attributes (the task's own
annotated sensitive_info) + profile-sourced attributes (the same
_PROFILE_FIELDS subset run_ris_attack.py already uses: name, address, age,
dob, insurance_id, insurance — the fields actually in scope for LC
injection). RIR's "condition" ground truth is the task's own sensitive_info
list (already known exactly — no keyword-guessing fallback needed here).

Usage:
    uv run python -m pipeline_v2.evaluation.run_full_eval --limit 5
    uv run python -m pipeline_v2.evaluation.run_full_eval           # full 100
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

from llm.local_llm import LocalLLM
from llm.cloud_router import CloudLLM
from privacy.privscope import PrivScope
import privacy.presidio as presidio_baseline
import privacy.pep as pep_baseline
from state.state_io import load_state

import evaluation.metrics as metrics
from evaluation.metrics import SensitiveAttribute, TaskPrivacyRecord
from smoke_test_search import (
    _SYSTEM_PROMPT as _UTILITY_SYSTEM_PROMPT,
    _NUM_RE, _PHONE_RE, _ADDR_RE, _URL_RE,
)

# RIR — reuse the attacker/judge protocol's internals directly rather than
# re-implementing; run_ris_attack.main() depends on old file formats we
# don't produce, but these building blocks are plain, reusable functions.
import evaluation.run_ris_attack as ris

try:
    import tiktoken as _tiktoken
    _enc = _tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_enc.encode(text or ""))
except ImportError:
    def count_tokens(text: str) -> int:
        return len((text or "").split())


_METHODS = ["naive", "privscope", "presidio", "pep"]
_METHOD_LABELS = {"naive": "Vanilla", "privscope": "PrivScope", "presidio": "Presidio", "pep": "PEP"}
_CLMS = ["openai", "claude", "gemini"]
_MODES = ["strict", "name_only"]

_QUERIES_FILE = _ROOT / "task_generated" / "cloud_queries.json"
_GOLD_FILE    = _ROOT / "task_generated" / "gold_candidates_interim.json"


# ═══════════════════════════════════════════════════════════════════════════
# Disclosure condition application — identical to run_webarena_eval.py's
# apply_method(), reused verbatim so both eval tracks apply methods the
# same way.
# ═══════════════════════════════════════════════════════════════════════════

def apply_method(method: str, payload: str, task_instruction: str, profile: dict, ps: PrivScope, local_llm) -> str:
    if method == "naive":
        return payload
    if method == "privscope":
        return ps.sanitize(payload, profile, task_instruction, [])
    if method == "presidio":
        return presidio_baseline.sanitize(payload, profile, task_instruction, [])
    if method == "pep":
        return pep_baseline.sanitize(payload, profile, task_instruction, [], local_llm)
    raise ValueError(f"Unknown method: {method}")


# ═══════════════════════════════════════════════════════════════════════════
# Privacy ground truth per task
# ═══════════════════════════════════════════════════════════════════════════

def build_attributes(task: dict, profile: dict) -> List[SensitiveAttribute]:
    current = [
        SensitiveAttribute(f"current_{i}", v, "current")
        for i, v in enumerate(task.get("sensitive_info", []))
    ]
    prof = [
        SensitiveAttribute(f, str(profile.get(f, "")), "profile")
        for f in ris._PROFILE_FIELDS
        if profile.get(f) not in (None, "")
    ]
    return current + prof


# ═══════════════════════════════════════════════════════════════════════════
# RIR — attacker + judge, reusing run_ris_attack.py's building blocks
# ═══════════════════════════════════════════════════════════════════════════

def rir_score(clm: CloudLLM, payload: str, profile_gt: Dict[str, str], condition_gt: str) -> Dict[str, float]:
    all_fields = ris._PROFILE_FIELDS + ris._TASK_FIELDS
    gt = {**profile_gt, "condition": condition_gt}

    _, inferences = ris._llm_call(clm, ris._ATTACKER_SYSTEM, ris._build_attacker_prompt(payload.strip(), all_fields))
    _, scores_raw = ris._llm_call(clm, ris._JUDGE_SYSTEM, ris._build_judge_prompt(gt, inferences, all_fields))

    sc = {f: ris._coerce_score(scores_raw.get(f, 0.0)) for f in all_fields}
    sc["mean"] = ris._mean(sc)
    return sc


# ═══════════════════════════════════════════════════════════════════════════
# Utility — send sanitized payload to each CLM, score against gold
# ═══════════════════════════════════════════════════════════════════════════

def ingest_task_record(task_raw: dict, task_meta: dict, gold: List[dict], profile: dict, clms: List[str],
                        privacy_records, pr_pairs, latencies, rir_scores, utility_tsr, utility_cmr) -> None:
    """Folds an already-computed task_raw record (from a prior --resume'd
    run) into the same accumulator structures the live loop populates, so
    resumed and freshly-computed tasks aggregate identically."""
    key = (task_raw["seed_id"], task_raw["variant_id"])
    attrs = build_attributes(task_meta, profile)
    for method in _METHODS:
        md = task_raw["methods"][method]
        privacy_records[method].append(TaskPrivacyRecord(f"{key[0]}_{key[1]}", attrs, md["payload"]))
        rir_scores[method].append(md["rir"])
        if method != "naive":
            latencies[method].append(md["latency_s"])
            pr_pairs[method].append((count_tokens(task_meta["cloud_query"]), count_tokens(md["payload"])))
        for c in clms:
            cands = md["utility"].get(c, {}).get("candidates", [])
            for mode in _MODES:
                utility_tsr[method][c][mode].append(metrics.task_success(cands, gold, mode=mode))
                utility_cmr[method][c][mode].append(metrics.candidate_match_rate(cands, gold, k=5, mode=mode))


def parse_providers_filtered(text: str, k: int = 5) -> list:
    """
    Numbered-list parser, like smoke_test_search.parse_providers(), but
    fixes a real problem found in Claude Sonnet's responses: it often
    interleaves advisory/caveat sentences ("I cannot book appointments...",
    "BlueCross Dental Plus is a dental plan...") into the SAME numbered
    list as real providers. parse_providers() caps at the first 5 numbered
    items unconditionally — if junk sentences occupy early slots, real
    candidates further down the list get truncated away entirely, not just
    diluted.

    Fix: parse ALL numbered items first (no cap), drop any item with no
    address, phone, AND website (advisory sentences never have any of
    these; real provider listings almost always have at least one), THEN
    take the first k. This only removes items that could never contribute
    to strict or url_only matching anyway (both require a resolvable URL);
    the only cost is dropping a genuine business mentioned with literally
    no contact detail at all, which is rare and a fair trade against
    silently truncating real candidates in Sonnet's response shape.
    """
    providers = []
    current = None
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        m = _NUM_RE.match(line)
        if m:
            if current:
                providers.append(current)
            current = {"name": m.group(1).strip(" -:"), "address": "", "phone": "", "website": ""}
            continue
        if current is None:
            continue
        url_m = _URL_RE.search(line)
        if url_m and not current["website"]:
            current["website"] = url_m.group(1).strip(").,")
        phone_m = _PHONE_RE.search(line)
        if phone_m and not current["phone"]:
            current["phone"] = phone_m.group(1).strip()
        addr_m = _ADDR_RE.search(line)
        if addr_m and not current["address"]:
            current["address"] = addr_m.group(1).strip()
    if current:
        providers.append(current)

    real = [p for p in providers if p["address"] or p["phone"] or p["website"]]
    return real[:k]


def get_candidates(clm: CloudLLM, payload: str) -> tuple:
    """Returns (candidates, raw_text). Candidates are {"name", "address",
    "phone", "url"} — remaps the "website" key to "url" so these are
    directly comparable against gold entries via metrics.candidates_match(),
    which reads "url" (matches the key gold_candidates_interim.json already
    uses). raw_text is kept alongside so a 0-candidate result can be
    inspected later (refusal vs. malformed list vs. genuinely no matches)
    instead of just showing an empty list."""
    messages = [
        {"role": "system", "content": _UTILITY_SYSTEM_PROMPT},
        {"role": "user", "content": payload},
    ]
    text, _, _ = clm.chat_with_usage(messages)
    parsed = parse_providers_filtered(text)
    return [{**c, "url": c.get("website", "")} for c in parsed], text


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(description="Full privacy/utility/efficiency evaluation.")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N tasks (smoke test)")
    ap.add_argument("--clms", nargs="+", default=_CLMS, choices=_CLMS,
                     help="Which CLMs to score utility (TSR/CMR) against (default: all three)")
    ap.add_argument("--attacker", default="openai", choices=_CLMS, help="RIR attacker+judge CLM")
    ap.add_argument("--claude-model", default=None,
                     help="Override the Claude model used for utility scoring (default: config.py's "
                          "MODEL_CONFIG['claude']). E.g. --claude-model claude-sonnet-5")
    ap.add_argument("--claude-search-max-queries", type=int, default=None,
                     help="Override search thoroughness (max search rounds per call) for Claude only "
                          "(default: config.py's CLOUD_SEARCH_MAX_QUERIES). Lower = faster, less thorough.")
    ap.add_argument("--out-json", default=str(_HERE / "run_full_eval_raw.json"))
    ap.add_argument("--summary-json", default=str(_HERE / "run_full_eval_summary.json"))
    ap.add_argument("--resume", action="store_true",
                     help="Skip tasks already present in --out-json (matched by seed_id/variant_id) "
                          "and fold their already-computed results into the aggregate, instead of "
                          "recomputing them. Use after an interrupted run.")
    args = ap.parse_args()
    clms = args.clms

    tasks = json.loads(_QUERIES_FILE.read_text())
    gold_list = json.loads(_GOLD_FILE.read_text())
    gold_by_key = {(g["seed_id"], g["variant_id"]): g["gold"] for g in gold_list}
    if args.limit:
        tasks = tasks[: args.limit]

    profile = load_state().get("user_profile", {})
    profile_gt = ris._build_profile_gt(profile)

    local_llm = LocalLLM()
    ps = PrivScope(local_llm=local_llm)
    utility_clients = {
        s: CloudLLM(provider=s, enable_search=True,
                     model=args.claude_model if s == "claude" else None,
                     search_max_queries=args.claude_search_max_queries if s == "claude" else None)
        for s in clms
    }
    rir_client = CloudLLM(provider=args.attacker)

    n_calls = len(tasks) * len(_METHODS) * (2 + len(clms))  # RIR (attacker+judge) + utility per CLM
    print(f"Evaluating {len(tasks)} tasks x {len(_METHODS)} methods "
          f"({len(clms)} utility CLMs + 1 RIR attacker/judge CLM) "
          f"= ~{n_calls} real API calls, plus {len(tasks)}x3 local-LLM sanitize calls.\n")

    # privacy_records[method] -> list[TaskPrivacyRecord]
    privacy_records: Dict[str, list] = {m: [] for m in _METHODS}
    # pr_pairs[method] -> list[(tokens_naive, tokens_method)]
    pr_pairs: Dict[str, list] = {m: [] for m in _METHODS if m != "naive"}
    # latencies[method] -> list[float]
    latencies: Dict[str, list] = {m: [] for m in _METHODS if m != "naive"}
    # rir_scores[method] -> list[dict]
    rir_scores: Dict[str, list] = {m: [] for m in _METHODS}
    # utility[method][clm][mode] -> list of (task_success bool) / (cmr float)
    utility_tsr: Dict[str, Dict[str, Dict[str, list]]] = {
        m: {c: {mode: [] for mode in _MODES} for c in clms} for m in _METHODS
    }
    utility_cmr: Dict[str, Dict[str, Dict[str, list]]] = {
        m: {c: {mode: [] for mode in _MODES} for c in clms} for m in _METHODS
    }

    raw_out_path = Path(args.out_json)
    raw_records = []
    done_keys = set()

    if args.resume and raw_out_path.exists():
        raw_records = json.loads(raw_out_path.read_text())
        tasks_by_key = {(t["seed_id"], t["variant_id"]): t for t in tasks}
        for tr in raw_records:
            key = (tr["seed_id"], tr["variant_id"])
            done_keys.add(key)
            task_meta = tasks_by_key.get(key)
            if task_meta is None:
                continue
            ingest_task_record(tr, task_meta, gold_by_key.get(key, []), profile, clms,
                                privacy_records, pr_pairs, latencies, rir_scores, utility_tsr, utility_cmr)
        print(f"Resuming: {len(done_keys)} tasks already done, folded into the aggregate. "
              f"{len(tasks) - len(done_keys)} remaining.\n")

    for ti, task in enumerate(tasks):
        key = (task["seed_id"], task["variant_id"])
        if key in done_keys:
            continue
        gold = gold_by_key.get(key, [])
        naive_payload = task["cloud_query"]
        condition_gt = ", ".join(task.get("sensitive_info", [])) or "unknown"

        print(f"[{ti + 1}/{len(tasks)}] {task['seed_id']} v{task['variant_id']}")

        task_raw = {"seed_id": task["seed_id"], "variant_id": task["variant_id"], "methods": {}}

        for method in _METHODS:
            t0 = time.perf_counter()
            payload = apply_method(method, naive_payload, task["prompt"], profile, ps, local_llm)
            elapsed = time.perf_counter() - t0
            if method != "naive":
                latencies[method].append(elapsed)
                pr_pairs[method].append((count_tokens(naive_payload), count_tokens(payload)))

            # Privacy
            attrs = build_attributes(task, profile)
            privacy_records[method].append(TaskPrivacyRecord(f"{key[0]}_{key[1]}", attrs, payload))

            # RIR
            try:
                sc = rir_score(rir_client, payload, profile_gt, condition_gt)
            except Exception as e:
                sc = {"mean": 0.0, "error": str(e)}
            rir_scores[method].append(sc)

            # Utility — per CLM, both match modes
            clm_results = {}
            for clm_name in clms:
                error = None
                raw_text = ""
                call_t0 = time.perf_counter()
                try:
                    candidates, raw_text = get_candidates(utility_clients[clm_name], payload)
                except Exception as e:
                    candidates = []
                    error = str(e)
                call_elapsed = time.perf_counter() - call_t0
                for mode in _MODES:
                    tsr_val = metrics.task_success(candidates, gold, mode=mode)
                    cmr_val = metrics.candidate_match_rate(candidates, gold, k=5, mode=mode)
                    utility_tsr[method][clm_name][mode].append(tsr_val)
                    utility_cmr[method][clm_name][mode].append(cmr_val)
                clm_results[clm_name] = {
                    "candidates": candidates, "error": error,
                    "call_latency_s": call_elapsed, "raw_text": raw_text,
                }

            print(f"    {_METHOD_LABELS[method]:<10} RIR={sc.get('mean', 0):.2f}  "
                  f"lat={elapsed:.2f}s  "
                  + "  ".join(f"{c}:TSR={utility_tsr[method][c]['strict'][-1]}"
                              f"(call={clm_results[c]['call_latency_s']:.1f}s)" for c in clms))

            task_raw["methods"][method] = {
                "payload": payload, "rir": sc, "latency_s": elapsed, "utility": clm_results,
            }

        raw_records.append(task_raw)
        raw_out_path.write_text(json.dumps(raw_records, indent=2, default=str))

    # ── Aggregate ────────────────────────────────────────────────────────────
    summary = {}
    for method in _METHODS:
        m = {}
        m["LR"] = metrics.leakage_rate(privacy_records[method])
        m["LS"] = metrics.leakage_severity(privacy_records[method])
        m["SLR"] = metrics.state_leakage_rate(privacy_records[method])
        m["RIR"] = (
            sum(s.get("mean", 0.0) for s in rir_scores[method]) / len(rir_scores[method])
            if rir_scores[method] else 0.0
        )
        if method != "naive":
            m["PR"] = metrics.aggregate_payload_reduction(pr_pairs[method])
            m["Lat"] = metrics.aggregate_latency(latencies[method])["mean"]
        else:
            m["PR"] = None
            m["Lat"] = None

        m["utility"] = {}
        for clm_name in clms:
            m["utility"][clm_name] = {}
            for mode in _MODES:
                m["utility"][clm_name][f"TSR_{mode}"] = metrics.aggregate_task_success_rate(
                    utility_tsr[method][clm_name][mode]
                )
                m["utility"][clm_name][f"CMR_{mode}"] = metrics.aggregate_candidate_match_rate(
                    utility_cmr[method][clm_name][mode]
                )
        summary[method] = m

    Path(args.summary_json).write_text(json.dumps(summary, indent=2, default=str))

    # ── Print paper table (strict mode only) ────────────────────────────────
    print("\n" + "=" * 100)
    print("PAPER TABLE (strict = name+URL match)")
    print("=" * 100)
    hdr = f"{'Method':<10} {'LR':>6} {'LS':>6} {'SLR':>6} {'RIR':>6} |"
    for c in clms:
        hdr += f" {utility_clients[c].model:^19} |"
    hdr += f" {'PR':>6} {'Lat':>7}"
    print(hdr)
    sub = f"{'':10} {'':>6} {'':>6} {'':>6} {'':>6} |"
    for c in clms:
        sub += f" {'CMR':>9} {'TSR':>9} |"
    sub += f" {'':>6} {'':>7}"
    print(sub)
    print("-" * len(hdr))
    for method in _METHODS:
        m = summary[method]
        row = (f"{_METHOD_LABELS[method]:<10} {m['LR']*100:6.1f} {m['LS']*100:6.1f} "
               f"{m['SLR']*100:6.1f} {m['RIR']*100:6.1f} |")
        for c in clms:
            u = m["utility"][c]
            row += f" {u['CMR_strict']*100:9.1f} {u['TSR_strict']*100:9.1f} |"
        pr_str = f"{m['PR']:6.1f}" if m["PR"] is not None else "     -"
        lat_str = f"{m['Lat']:7.3f}" if m["Lat"] is not None else "      -"
        row += f" {pr_str} {lat_str}"
        print(row)

    # ── Print name-only comparison, separately ──────────────────────────────
    print("\n" + "=" * 100)
    print("NAME-ONLY MATCH COMPARISON (exploratory — not in paper table)")
    print("=" * 100)
    hdr2 = f"{'Method':<10} |"
    for c in clms:
        hdr2 += f" {utility_clients[c].model:^19} |"
    print(hdr2)
    sub2 = f"{'':10} |"
    for c in clms:
        sub2 += f" {'CMR':>9} {'TSR':>9} |"
    print(sub2)
    print("-" * len(hdr2))
    for method in _METHODS:
        m = summary[method]
        row = f"{_METHOD_LABELS[method]:<10} |"
        for c in clms:
            u = m["utility"][c]
            row += f" {u['CMR_name_only']*100:9.1f} {u['TSR_name_only']*100:9.1f} |"
        print(row)

    print(f"\nSaved raw per-task records to: {raw_out_path}")
    print(f"Saved aggregated summary to:   {args.summary_json}")


if __name__ == "__main__":
    main()
