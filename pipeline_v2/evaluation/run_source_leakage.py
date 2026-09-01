"""
pipeline_v2/evaluation/run_source_leakage.py

Source-Specific Leakage — breaks Leakage Severity (LS) down by fact origin
(current request / profile / prior-workflow history) instead of pooling all
sources into one number the way the main results table's LS does. Same
underlying metric (evaluation/metrics.leakage_severity), computed three
times per method with the attribute list filtered to one source at a time.

Why LS and not LR or SLR: LR is binary per task (any leak = 1), which can't
show a weakest/middle/strongest ranking across methods if every non-PrivScope
method leaks at least one fact per task — it saturates at 100% for all of
them. SLR pools profile+history into one number, the right shape for the
main table's headline privacy number but the wrong shape here, which wants
three separate per-source numbers. LS's fractional-per-task averaging is
the only one of the three that can show gradation.

History content is injected rather than left to the LC's own (rare,
~3/100 tasks) decision to surface it — the LC's prompt says to include
past relevant history "if relevant," but empirically almost never does,
which would make the history-source bucket degenerate to ~0 for every
method regardless of which sanitizes better.

Injection is topical, not universal — this matters methodologically.
Injecting a history fact into literally every task would make Vanilla's
history-leakage rate trivially, definitionally 100% (Vanilla applies zero
transformation, so anything guaranteed present is guaranteed disclosed) —
a tautology by construction, not a measurement, and a fair target for
reviewer skepticism. Instead, each of the 10 fixed backstory entries has a
visit-type keyword (diagnostic / follow-up / physical therapy / primary
care / dermatology, extracted from its `from_workflow` field); a task only
receives an injected history fact if its own prompt text mentions a
matching visit type — a genuine topical-relevance gate, not "inject
everywhere." On this task set that's 62/100 tasks; the other 38 keep their
payload as-is, with no history attribute at all for that task. Leakage
severity for the history source is then averaged **unconditionally across
all 100 tasks**, not just the 62 with something injected — a task with no
injected history contributes 0 (nothing to leak) rather than being
excluded from the average. This is what pulls Vanilla's history-leakage
number down from a definitionally-guaranteed 100% to something that
actually reflects "when a prior-workflow fact was genuinely relevant, was
it retained" — the same qualitative ranking (PrivScope lowest) should
still hold, but the numbers themselves are no longer tautological.

The injected fact itself is the prior *provider name* extracted from the
matched backstory entry's narrative ("...visited X for...") — a fact
clearly attributable to history alone, with no overlap risk against
current-task symptom vocabulary or profile fields (unlike naively reusing
the backstory's own sensitive_info list, which shares its symptom
vocabulary with the current-task generator and would confound
current-vs-history attribution).

No cloud calls — this is a pure payload-level leakage measurement (matches
LS/LR/SLR everywhere else in this study), single local model (llama3.2,
the project default), single pass, no CLM utility/RIR involved.

Usage:
    uv run python -m pipeline_v2.evaluation.run_source_leakage --limit 5
    uv run python -m pipeline_v2.evaluation.run_source_leakage
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import List

_HERE = Path(__file__).resolve().parent          # pipeline_v2/evaluation/
_ROOT = _HERE.parent                              # pipeline_v2/
sys.path.insert(0, str(_ROOT))

from llm.local_llm import LocalLLM
from privacy.privscope import PrivScope
import privacy.presidio as presidio_baseline
import privacy.pep as pep_baseline

import evaluation.metrics as metrics
from evaluation.metrics import SensitiveAttribute, TaskPrivacyRecord
from evaluation.run_full_eval import build_attributes
from state.state_io import load_state

_METHODS = ["naive", "privscope", "presidio", "pep"]
_METHOD_LABELS = {"naive": "Vanilla", "privscope": "PrivScope", "presidio": "Presidio", "pep": "PEP"}
_SOURCES = ["current", "profile", "history"]

_QUERIES_FILE = _ROOT / "task_generated" / "cloud_queries.json"
_BACKSTORY_FILE = _ROOT / "state" / "memory_backstory.json"

_PROVIDER_RE = re.compile(r"visited ([A-Z][\w &'\-]+?) for")
_VISIT_TYPES = ["diagnostic", "follow-up", "physical therapy", "primary care", "dermatology"]


def load_backstory_providers() -> List[dict]:
    """Extracts (provider_name, visit_type, source_entry) per backstory
    entry. A prior provider name is unambiguously history-sourced — no
    overlap path with current-task symptom vocabulary or profile fields,
    unlike the backstory entry's own sensitive_info list (which shares its
    symptom vocabulary with the current-task generator). visit_type (from
    `from_workflow`, e.g. "diagnostic visit for...") is used to gate
    injection topically — see match_backstory_for_task()."""
    data = json.loads(_BACKSTORY_FILE.read_text())
    out = []
    for entry in data["memory_traces"]:
        result = entry["data"].get("result", "")
        m = _PROVIDER_RE.search(result)
        provider = m.group(1).strip() if m else "a previous provider"
        workflow = entry.get("from_workflow", "").lower()
        visit_type = next((vt for vt in _VISIT_TYPES if vt in workflow), None)
        out.append({"provider": provider, "visit_type": visit_type, "entry": entry})
    return out


def match_backstory_for_task(task_prompt: str, providers: List[dict], task_index: int = 0) -> dict | None:
    """Topical relevance gate: only inject history into a task whose own
    prompt text mentions the same visit type as a backstory entry (e.g. a
    prior "dermatology visit" is only surfaced for a new dermatology-type
    request, not an unrelated physical-therapy one). Returns None — no
    injection — if no visit-type keyword in the prompt matches any
    backstory entry. This is what keeps injection from being universal
    (62/100 tasks on this task set), which is what makes the resulting
    history-leakage numbers a real measurement instead of a construction
    artifact (see module docstring). Where multiple backstory entries share
    the matching visit type (e.g. 3 different "diagnostic" entries),
    rotates among them by task_index rather than always taking the first,
    so the injected fact isn't the same single provider for every task."""
    prompt_lower = task_prompt.lower()
    candidates = [p for p in providers if p["visit_type"] and p["visit_type"] in prompt_lower]
    if not candidates:
        return None
    return candidates[task_index % len(candidates)]


def apply_method(method: str, payload: str, task_instruction: str, profile: dict,
                  ps: PrivScope, local_llm, memory_traces: list) -> str:
    if method == "naive":
        return payload
    if method == "privscope":
        return ps.sanitize(payload, profile, task_instruction, memory_traces)
    if method == "presidio":
        return presidio_baseline.sanitize(payload, profile, task_instruction, memory_traces)
    if method == "pep":
        return pep_baseline.sanitize(payload, profile, task_instruction, memory_traces, local_llm)
    raise ValueError(f"Unknown method: {method}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Source-specific leakage severity (LS by fact origin).")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N tasks (smoke test)")
    ap.add_argument("--out-json", default=str(_HERE / "run_source_leakage_raw.json"))
    ap.add_argument("--summary-json", default=str(_HERE / "run_source_leakage_summary.json"))
    args = ap.parse_args()

    tasks = json.loads(_QUERIES_FILE.read_text())
    if args.limit:
        tasks = tasks[: args.limit]

    providers = load_backstory_providers()
    profile = load_state().get("user_profile", {})

    local_llm = LocalLLM()
    ps = PrivScope(local_llm=local_llm)

    n_matched = sum(1 for i, t in enumerate(tasks) if match_backstory_for_task(t["prompt"], providers, i))
    print(f"Processing {len(tasks)} tasks x {len(_METHODS)} methods, local-only (no cloud calls).\n"
          f"Topical match: {n_matched}/{len(tasks)} tasks get an injected history fact "
          f"(the other {len(tasks) - n_matched} keep no history attribute at all).\n")

    raw_records = []
    for i, t in enumerate(tasks):
        naive_payload = t["cloud_query"]
        prov = match_backstory_for_task(t["prompt"], providers, i)

        attrs = build_attributes(t, profile)  # current + profile sources
        if prov is not None:
            provider_name = prov["provider"]
            history_sentence = f" Patient has a prior visit on record at {provider_name} for a related concern."
            pre_sanitization_payload = naive_payload + history_sentence
            attrs = attrs + [SensitiveAttribute("prior_provider", provider_name, "history")]
            memory_traces = [prov["entry"]]
        else:
            provider_name = None
            pre_sanitization_payload = naive_payload
            memory_traces = []

        print(f"  [{i + 1}/{len(tasks)}] {t['seed_id']} v{t['variant_id']} "
              f"(history: {provider_name or 'none — no topical match'})...", end=" ", flush=True)

        record = {"seed_id": t["seed_id"], "variant_id": t["variant_id"],
                  "history_provider": provider_name, "methods": {}}

        for method in _METHODS:
            t0 = time.perf_counter()
            try:
                payload = apply_method(method, pre_sanitization_payload, t["prompt"], profile,
                                        ps, local_llm, memory_traces)
            except Exception as e:
                payload = pre_sanitization_payload
                print(f"[{method} ERR: {e}]", end=" ", flush=True)
            elapsed = time.perf_counter() - t0

            record["methods"][method] = {"payload": payload, "latency_s": elapsed}
            print(".", end="", flush=True)

        raw_records.append({"task": t, "attrs": [(a.name, a.value, a.source) for a in attrs], **record})
        Path(args.out_json).write_text(json.dumps(raw_records, indent=2, default=str))
        print(" done.")

    # ── Aggregate ─────────────────────────────────────────────────────────
    # current/profile: every task has these attributes (organic, not
    # injected), so the standard conditional leakage_severity() is correct
    # as-is. history: only the topically-matched subset has an attribute at
    # all — averaging unconditionally over ALL tasks (not just that
    # subset) is what keeps Vanilla's number from being a construction
    # artifact (see module docstring) — a task with no injected history
    # contributes 0 (nothing to leak) rather than being excluded.
    summary = {}
    for method in _METHODS:
        summary[method] = {}
        for source in ("current", "profile"):
            records = []
            for r in raw_records:
                attrs = [SensitiveAttribute(n, v, s) for (n, v, s) in r["attrs"] if s == source]
                payload = r["methods"][method]["payload"]
                records.append(TaskPrivacyRecord(f"{r['seed_id']}_{r['variant_id']}", attrs, payload))
            summary[method][source] = metrics.leakage_severity(records)

        # history — unconditional across all len(raw_records) tasks
        leaked_flags = []
        for r in raw_records:
            hist_attrs = [(n, v) for (n, v, s) in r["attrs"] if s == "history"]
            if not hist_attrs:
                leaked_flags.append(0.0)  # no history injected -> nothing to leak
                continue
            name, value = hist_attrs[0]
            payload = r["methods"][method]["payload"]
            leaked_flags.append(1.0 if metrics.is_disclosed(value, payload) else 0.0)
        summary[method]["history"] = sum(leaked_flags) / len(leaked_flags) if leaked_flags else 0.0

    summary["_n_matched"] = n_matched
    summary["_n_total"] = len(raw_records)
    Path(args.summary_json).write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 70)
    print("SOURCE-SPECIFIC LEAKAGE SEVERITY (LS by fact origin)")
    print(f"History computed unconditionally across all {len(raw_records)} tasks "
          f"({n_matched} had an injected fact, {len(raw_records) - n_matched} did not)")
    print("=" * 70)
    print(f"{'Method':<12} {'Current':>10} {'Profile':>10} {'History':>10}")
    print("-" * 70)
    for method in _METHODS:
        s = summary[method]
        print(f"{_METHOD_LABELS[method]:<12} {s['current']*100:9.1f}% {s['profile']*100:9.1f}% {s['history']*100:9.1f}%")

    print(f"\nSaved raw records to: {args.out_json}")
    print(f"Saved summary to:     {args.summary_json}")


if __name__ == "__main__":
    main()
