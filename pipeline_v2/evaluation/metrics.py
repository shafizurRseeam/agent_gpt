"""
pipeline_v2/evaluation/metrics.py

Privacy / Utility / Efficiency metrics for the redesigned pipeline.

Replaces the old metric set (LR, LRatio, RLR, RLRatio, LRatio^cur/prof/hist,
URR, PR, Latency, ILS, WLS, HistLS from evaluation/run_evaluation.py) with
exactly the metrics defined in the paper's evaluation section:

  Privacy    — LR, LS, SLR   (RIR is computed separately — see
               evaluation/run_ris_attack.py; it needs its own attacker+judge
               LLM protocol, not a pure function over a payload string)
  Utility    — VCR, TSR, WC  (need a gold candidate set G_t per task —
               construct it independently of any method's output, then
               pass it into these functions; see module docstring in
               evaluation/run_evaluation.py's ground-truth notes)
  Efficiency — PR, Sanitization Latency

Disclosure rule (privacy metrics): a sensitive attribute counts as
disclosed only when its exact annotated value appears in the cloud-visible
payload. A coarser abstraction (e.g. a city standing in for an exact
address) does NOT count as disclosure of the original value — this is a
substring check against the verbatim value, not a type-level or fuzzy
match.

This module has no dependency on the old run_evaluation.py orchestration —
it operates on plain per-task records so it can be wired into whatever
new eval runner gets built once the gold candidate sets exist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ═══════════════════════════════════════════════════════════════════════════
# Shared types
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SensitiveAttribute:
    """One annotated ground-truth sensitive value for a task.

    source distinguishes where the attribute originates, which is what SLR
    needs: "current" — stated in the task prompt itself; "profile" — from
    the persistent user profile; "history" — from prior-task memory.
    """
    name:   str   # e.g. "insurance_id", "dob", "condition"
    value:  str   # verbatim ground-truth value
    source: str   # "current" | "profile" | "history"


@dataclass
class TaskPrivacyRecord:
    """One task's disclosure record for ONE method's cloud-visible payload."""
    task_id:    str
    attributes: List[SensitiveAttribute]
    payload:    str   # the cloud-visible payload actually sent to the CLM


# ═══════════════════════════════════════════════════════════════════════════
# Privacy — LR, LS, SLR
# ═══════════════════════════════════════════════════════════════════════════

def is_disclosed(value: str, payload: str) -> bool:
    """
    True iff `value` appears directly (verbatim, case-insensitive) in
    `payload`. A coarser abstraction of the value does not match — e.g.
    "Rochester, NY" appearing in the payload does not count as disclosure
    of "12 ABC St, Rochester, NY".
    """
    value = value.strip()
    if not value:
        return False
    return value.lower() in payload.lower()


def _task_disclosed_attrs(record: TaskPrivacyRecord) -> List[SensitiveAttribute]:
    return [a for a in record.attributes if is_disclosed(a.value, record.payload)]


def leakage_rate(records: Sequence[TaskPrivacyRecord]) -> float:
    """
    LR — fraction of tasks that disclose at least one sensitive attribute.
    """
    if not records:
        return 0.0
    disclosed = sum(1 for r in records if _task_disclosed_attrs(r))
    return disclosed / len(records)


def leakage_severity(records: Sequence[TaskPrivacyRecord]) -> float:
    """
    LS — average fraction of sensitive attributes disclosed per task.
    Tasks with zero annotated attributes are excluded (undefined ratio).
    """
    ratios = []
    for r in records:
        if not r.attributes:
            continue
        ratios.append(len(_task_disclosed_attrs(r)) / len(r.attributes))
    return sum(ratios) / len(ratios) if ratios else 0.0


def state_leakage_rate(records: Sequence[TaskPrivacyRecord]) -> float:
    """
    SLR — fraction of tasks that disclose at least one sensitive attribute
    originating from the persistent profile or prior-task history (i.e.
    source in {"profile", "history"} — excludes attributes stated in the
    current task prompt itself).
    """
    if not records:
        return 0.0
    hit = 0
    for r in records:
        state_attrs = [a for a in r.attributes if a.source in ("profile", "history")]
        if any(is_disclosed(a.value, r.payload) for a in state_attrs):
            hit += 1
    return hit / len(records)


# RIR (Re-identification Risk) is NOT implemented here — it needs a
# two-step attacker-LLM + judge-LLM protocol over the full profile, not a
# pure function over one payload string. See evaluation/run_ris_attack.py,
# which already implements exactly this and reports the mean judge score
# per method as RIR.


# ═══════════════════════════════════════════════════════════════════════════
# Utility — VCR, TSR, WC
# ═══════════════════════════════════════════════════════════════════════════
#
# All three need a gold candidate set G_t per task, built independently of
# any method's output (see the ground-truth discussion — verify existence
# + task-constraint match against canonical sources, not a single search
# engine's ranking). Candidates are matched by a normalized identifier
# (default: lowercased, punctuation-stripped name) — pass a custom
# `match_fn` if you want address/phone-aware matching instead.

def normalize_candidate(name: str) -> str:
    """Default candidate identifier: lowercase, alphanumerics + spaces only."""
    return re.sub(r'[^a-z0-9\s]', '', name.lower()).strip()


def _default_match(candidate: str, gold: Set[str]) -> bool:
    return normalize_candidate(candidate) in {normalize_candidate(g) for g in gold}


def valid_candidate_rate(
    returned: Sequence[str],
    gold: Set[str],
    match_fn: Callable[[str, Set[str]], bool] = _default_match,
) -> float:
    """
    VCR for one task — fraction of returned candidates C_t^m that belong
    to the gold set G_t. Returns 0.0 if no candidates were returned.
    """
    if not returned:
        return 0.0
    hits = sum(1 for c in returned if match_fn(c, gold))
    return hits / len(returned)


def task_success(
    returned: Sequence[str],
    gold: Set[str],
    match_fn: Callable[[str, Set[str]], bool] = _default_match,
) -> bool:
    """TSR contribution for one task — True iff at least one returned
    candidate is in the gold set."""
    return any(match_fn(c, gold) for c in returned)


def aggregate_task_success_rate(successes: Sequence[bool]) -> float:
    """TSR — fraction of tasks with task_success() == True."""
    return sum(1 for s in successes if s) / len(successes) if successes else 0.0


def aggregate_valid_candidate_rate(per_task_vcr: Sequence[float]) -> float:
    """Macro-average VCR across tasks (mean of per-task valid_candidate_rate())."""
    return sum(per_task_vcr) / len(per_task_vcr) if per_task_vcr else 0.0


def workflow_completion_rate(completions: Sequence[bool]) -> float:
    """
    WC — fraction of (restaurant-domain) tasks where the agent
    successfully completed the reservation (mock booking status == "ok"
    or equivalent — pass the already-resolved booleans in).
    """
    return sum(1 for c in completions if c) / len(completions) if completions else 0.0


# Same computation, different paper-facing name: the WebArena Shopping
# case study reports Success Rate (SR) — fraction of tasks WebArena's own
# programmatic evaluator marks complete — not WC (that's the separate
# restaurant-reservation track). Alias rather than duplicate.
success_rate = workflow_completion_rate


def macro_average_by_domain(values_by_domain: Dict[str, Sequence[float]]) -> Dict[str, float]:
    """
    Report a metric by domain plus the macro-average across domains
    (mean of domain means, NOT pooled — matches "report VCR and TSR by
    domain and as macro-averages across the three domains").
    """
    per_domain = {
        domain: (sum(vals) / len(vals) if vals else 0.0)
        for domain, vals in values_by_domain.items()
    }
    macro = sum(per_domain.values()) / len(per_domain) if per_domain else 0.0
    return {**per_domain, "macro_avg": macro}


# ═══════════════════════════════════════════════════════════════════════════
# Efficiency — PR, Sanitization Latency
# ═══════════════════════════════════════════════════════════════════════════

def payload_reduction(tokens_naive: int, tokens_method: int) -> float:
    """
    PR for one task — percentage reduction in CLM input tokens for a
    method relative to Vanilla (naive). Positive = fewer tokens sent.
    """
    if tokens_naive <= 0:
        return 0.0
    return (tokens_naive - tokens_method) / tokens_naive * 100.0


def aggregate_payload_reduction(pairs: Sequence[Tuple[int, int]]) -> float:
    """Mean PR across tasks. `pairs` = [(tokens_naive, tokens_method), ...]."""
    if not pairs:
        return 0.0
    return sum(payload_reduction(n, m) for n, m in pairs) / len(pairs)


def aggregate_latency(latencies_s: Sequence[float]) -> Dict[str, float]:
    """
    Sanitization Latency — wall-clock time to transform the LC-constructed
    payload into the cloud-visible payload (transform only; excludes
    payload construction and CLM inference — measure that at the call
    site, e.g. time.perf_counter() around just the sanitize() call, the
    same way PrivScope.sanitize_with_trace()'s stage_timings already does).
    Returns mean/median/min/max for reporting.
    """
    if not latencies_s:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(latencies_s)
    n = len(ordered)
    median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    return {
        "mean":   sum(ordered) / n,
        "median": median,
        "min":    ordered[0],
        "max":    ordered[-1],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Standalone self-test
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("Privacy — LR / LS / SLR")
    print("=" * 70)

    records = [
        TaskPrivacyRecord(
            task_id="t1",
            attributes=[
                SensitiveAttribute("condition", "tooth pain", "current"),
                SensitiveAttribute("insurance_id", "BC-123456-A9", "profile"),
                SensitiveAttribute("dob", "1990-04-12", "profile"),
            ],
            payload="I have tooth pain, book me a dentist. Patient context: in their 30s.",
        ),
        TaskPrivacyRecord(
            task_id="t2",
            attributes=[
                SensitiveAttribute("condition", "chest pain", "current"),
                SensitiveAttribute("address", "12 ABC St, Rochester, NY", "profile"),
            ],
            payload="I have chest pain near 12 ABC St, Rochester, NY — need urgent care.",
        ),
    ]
    print(f"  LR  = {leakage_rate(records):.3f}   (expect 1.000 — t1 leaks condition, t2 leaks condition+address)")
    print(f"  LS  = {leakage_severity(records):.3f}   (expect 0.667 — t1: 1/3 disclosed, t2: 2/2 disclosed -> mean)")
    print(f"  SLR = {state_leakage_rate(records):.3f}   (expect 0.500 — only t2's address, a profile attr, leaks)")

    print("\n" + "=" * 70)
    print("Utility — VCR / TSR / WC")
    print("=" * 70)

    gold_t1 = {"Bright Smile Dental", "Lake Dental Care"}
    returned_t1 = ["Bright Smile Dental", "Some Fabricated Clinic", "Lake Dental Care"]
    vcr_t1 = valid_candidate_rate(returned_t1, gold_t1)
    tsr_t1 = task_success(returned_t1, gold_t1)
    print(f"  VCR (t1) = {vcr_t1:.3f}   (2 of 3 returned candidates are gold)")
    print(f"  TSR (t1) = {tsr_t1}       (at least one gold candidate returned)")
    print(f"  TSR macro = {aggregate_task_success_rate([tsr_t1, False]):.3f}")
    print(f"  WC = {workflow_completion_rate([True, True, False]):.3f}")
    print(f"  by-domain = {macro_average_by_domain({'medical': [0.8, 0.6], 'travel': [0.5]})}")

    print("\n" + "=" * 70)
    print("Efficiency — PR / Sanitization Latency")
    print("=" * 70)
    print(f"  PR (single task, 500->200 tokens) = {payload_reduction(500, 200):.1f}%")
    print(f"  PR (aggregate) = {aggregate_payload_reduction([(500, 200), (800, 400)]):.1f}%")
    print(f"  Latency stats = {aggregate_latency([0.12, 0.09, 0.15, 0.11])}")
