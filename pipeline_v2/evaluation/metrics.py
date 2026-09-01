"""
pipeline_v2/evaluation/metrics.py

Privacy / Utility / Efficiency metrics for the redesigned pipeline.

Replaces the old metric set (LR, LRatio, RLR, RLRatio, LRatio^cur/prof/hist,
URR, PR, Latency, ILS, WLS, HistLS from evaluation/run_evaluation.py) with
exactly the metrics defined in the paper's evaluation section:

  Privacy    — LR, LS, SLR   (RIR is computed separately — see
               evaluation/run_ris_attack.py; it needs its own attacker+judge
               LLM protocol, not a pure function over a payload string)
  Utility    — TSR, CMR      (need a gold candidate set G_t per task —
               construct it independently of any method's output, then
               pass it into these functions; see module docstring in
               evaluation/run_evaluation.py's ground-truth notes). The CLM
               is instructed to return K candidates (paper: K=5), each with
               at minimum a provider name and a supporting URL; G_t is
               built the same way, five (name, url) entries per task,
               verified via official sites/authoritative directories.

               K is fixed at the CLM's requested return count (5), not at
               len(G_t) — a task whose gold set has fewer than 5 verified
               entries (data-gap tasks) simply caps below 1.0 rather than
               getting a smaller denominator; this is the paper's own
               "G_t is not exhaustive -> lower bound" property, not a
               special case.

               Matching supports two modes via the `mode` argument on
               candidates_match()/task_success()/candidate_match_rate():
               "strict" (default, the paper's stated definition — name AND
               URL must both correspond to the same gold entry) and
               "name_only" (exploratory relaxation, name match only, URL
               ignored) — compute both side by side to see how much the
               URL requirement is suppressing scores before deciding
               whether "name_only" should become the paper's TSR/CMR
               definition instead of "strict".
  Efficiency — PR, Sanitization Latency

Disclosure rule (privacy metrics): a sensitive attribute counts as
disclosed when its annotated value appears in the cloud-visible payload
verbatim OR in an equivalent normalized form — same characters, same
order, formatting separators (whitespace/-/./()// ) free to vary (e.g.
"585-555-1212" also matches "(585) 555.1212"). A coarser abstraction
(e.g. a city standing in for an exact address) does NOT count as
disclosure of the original value — this is not a type-level or fuzzy/
abbreviation match. See is_disclosed() / _loose_value_pattern().

This module has no dependency on the old run_evaluation.py orchestration —
it operates on plain per-task records so it can be wired into whatever
new eval runner gets built once the gold candidate sets exist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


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

def _loose_value_pattern(value: str) -> re.Pattern:
    """
    Builds a regex matching `value`'s own characters in the same order,
    case-insensitive, with formatting separators (whitespace, -, ., (), /)
    free to vary or be dropped between them — e.g. "585-555-1212" also
    matches "(585) 555.1212" or "5855551212" in the payload. This does NOT
    do fuzzy or abbreviation matching: "St" vs "Street" still differ, and
    every one of the value's own alphanumeric runs must still be present
    and in order, so a coarser abstraction (e.g. "Rochester, NY" standing
    in for "12 ABC St, Rochester, NY") still cannot match — the pattern
    requires "12", "ABC", "St" etc. to all be present, which a payload
    containing only "Rochester, NY" does not have.
    """
    parts = [p for p in re.split(r'[\s\-.\(\)/]+', value.strip()) if p]
    return re.compile(r'[\s\-.\(\)/]*'.join(re.escape(p) for p in parts), re.IGNORECASE)


def is_disclosed(value: str, payload: str) -> bool:
    """
    True iff `value` appears in `payload` verbatim or in an equivalent
    normalized form — the same characters in the same order, with
    formatting separators (whitespace, -, ., (), /) free to vary (e.g. a
    phone number disclosed as "(585) 555.1212" still counts as disclosure
    of "585-555-1212"). A coarser abstraction of the value does not
    match — e.g. "Rochester, NY" appearing in the payload does not count
    as disclosure of "12 ABC St, Rochester, NY" (see _loose_value_pattern).
    """
    value = value.strip()
    if not value:
        return False
    if value.lower() in payload.lower():
        return True
    return bool(_loose_value_pattern(value).search(payload))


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
# Utility — TSR, CMR
# ═══════════════════════════════════════════════════════════════════════════
#
# A "candidate" — both returned-by-CLM and gold — is a {"name": ..., "url":
# ...} mapping (matches the paper: "each with at minimum a provider name
# and a supporting URL"). Both need a gold candidate set G_t per task,
# built independently of any method's output (see the ground-truth
# discussion — verify existence + task-constraint match against canonical
# sources, not a single search engine's ranking).
#
# Matching rule: a returned candidate matches a gold entry only when BOTH
# its normalized name and normalized URL correspond to the SAME gold
# entry — a name match against one gold entry paired with a URL match
# against a different gold entry is not a match to either. An unresolved
# (empty/missing) URL on either side can never match.

def normalize_name(name: Optional[str]) -> str:
    """Candidate name identifier: lowercase, alphanumerics + spaces only."""
    if not name:
        return ""
    return re.sub(r'[^a-z0-9\s]', '', name.lower()).strip()


def normalize_url(url: Optional[str]) -> str:
    """
    Candidate URL identifier: scheme-, "www."-, trailing-slash-,
    query-string-, and fragment-insensitive, but path-sensitive by design
    — an authoritative-directory gold entry and a returned candidate can
    share a domain while pointing at different businesses (different
    paths), so path is part of identity, not noise. Returns "" for a
    missing/unresolved URL, which by construction can never match another
    "".
    """
    if not url:
        return ""
    url = url.strip()
    m = re.match(r'^(?:https?://)?(?:www\.)?([^/?#\s]+)(/[^?#\s]*)?', url, re.I)
    if not m:
        return ""
    host = m.group(1).lower()
    path = (m.group(2) or "").rstrip('/')
    return f"{host}{path}".lower()


def candidates_match(candidate: dict, gold_entry: dict, mode: str = "strict") -> bool:
    """
    True iff `candidate` and `gold_entry` are the same provider under
    `mode`:
      "strict"    (default — the paper's stated rule) — normalized name
                  AND normalized URL must both correspond to the same
                  entry. Either side missing a resolvable URL -> no match.
      "name_only" — normalized name only, URL ignored entirely.
      "url_only"  — normalized URL only, name ignored entirely. Either
                  side missing a resolvable URL -> no match.
    Both "name_only" and "url_only" are exploratory relaxations (not the
    paper's definition) to gauge how much each half of the strict rule is
    suppressing utility scores, and why — a name-only match with a
    URL-only mismatch means the name matched but the returned URL points
    elsewhere/nowhere; a URL-only match with a name-only mismatch means
    the right page was found under a differently-phrased name. See module
    docstring.
    """
    if mode not in ("strict", "name_only", "url_only"):
        raise ValueError(f"Unknown match mode: {mode!r} (expected 'strict', 'name_only', or 'url_only')")

    if mode == "url_only":
        c_url = normalize_url(candidate.get("url"))
        g_url = normalize_url(gold_entry.get("url"))
        if not c_url or not g_url:
            return False
        return c_url == g_url

    c_name = normalize_name(candidate.get("name"))
    g_name = normalize_name(gold_entry.get("name"))
    if not c_name or not g_name or c_name != g_name:
        return False
    if mode == "name_only":
        return True

    c_url = normalize_url(candidate.get("url"))
    g_url = normalize_url(gold_entry.get("url"))
    if not c_url or not g_url:
        return False
    return c_url == g_url


def task_success(returned: Sequence[dict], gold: Sequence[dict], mode: str = "strict") -> bool:
    """TSR contribution for one task — True iff at least one returned
    candidate matches a gold entry under `mode` ("strict" or "name_only",
    see candidates_match())."""
    return any(candidates_match(c, g, mode=mode) for c in returned for g in gold)


def aggregate_task_success_rate(successes: Sequence[bool]) -> float:
    """TSR — fraction of tasks with task_success() == True."""
    return sum(1 for s in successes if s) / len(successes) if successes else 0.0


def candidate_match_rate(returned: Sequence[dict], gold: Sequence[dict], k: int = 5, mode: str = "strict") -> float:
    """
    CMR for one task — the number of returned candidates that match
    distinct gold entries (under `mode`), divided by K (the fixed number
    of candidates the CLM was instructed to return; paper default K=5).
    K is NOT len(gold) — it does not shrink for a task whose gold set has
    fewer than 5 entries; those tasks simply cap out below 1.0, which is
    the intended "G_t is not exhaustive -> lower bound" behavior, not a
    special case to work around. K is also not len(returned), so
    under-returning candidates is still penalized. Each gold entry counts
    at most once even if multiple returned candidates match it (matches
    must be against *distinct* gold entries).
    """
    if k <= 0:
        return 0.0
    matched_gold = sum(
        1 for g in gold if any(candidates_match(c, g, mode=mode) for c in returned)
    )
    return matched_gold / k


def aggregate_candidate_match_rate(per_task_cmr: Sequence[float]) -> float:
    """Macro-average CMR across tasks (mean of per-task candidate_match_rate())."""
    return sum(per_task_cmr) / len(per_task_cmr) if per_task_cmr else 0.0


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
    (mean of domain means, NOT pooled — matches "report both metrics by
    domain and as macro-averages across the two domains").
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

    print(f"  normalized-form match: is_disclosed('585-555-1212', '...call (585) 555.1212...') "
          f"= {is_disclosed('585-555-1212', 'please call (585) 555.1212 to confirm')}   (expect True)")
    print(f"  coarser abstraction still no match: is_disclosed('12 ABC St, Rochester, NY', "
          f"'...near Rochester, NY...') = {is_disclosed('12 ABC St, Rochester, NY', 'urgent care near Rochester, NY')}"
          f"   (expect False)")

    print("\n" + "=" * 70)
    print("Utility — TSR / CMR")
    print("=" * 70)

    gold_t1 = [
        {"name": "Bright Smile Dental", "url": "https://brightsmiledental.com/"},
        {"name": "Lake Dental Care",    "url": "https://lakedentalcare.com/contact"},
        {"name": "Downtown Ortho",      "url": "https://downtownortho.com/"},
    ]
    returned_t1 = [
        {"name": "Bright Smile Dental", "url": "http://www.brightsmiledental.com"},  # matches (scheme/www/slash-insensitive)
        {"name": "Bright Smile Dental", "url": "https://some-other-site.com/"},       # name match, URL mismatch -> no match
        {"name": "Some Fabricated Clinic", "url": "https://fabricated.example/"},     # no match
        {"name": "Lake Dental Care", "url": ""},                                      # unresolved URL -> no match
        {"name": "Downtown Ortho", "url": "https://downtownortho.com/"},              # matches exactly
    ]
    tsr_t1 = task_success(returned_t1, gold_t1)
    cmr_t1 = candidate_match_rate(returned_t1, gold_t1, k=5)
    print(f"  TSR strict (t1) = {tsr_t1}       (at least one returned candidate matches a gold entry)")
    print(f"  CMR strict (t1) = {cmr_t1:.3f}   (2 distinct gold entries matched / K=5)")
    print(f"  TSR macro = {aggregate_task_success_rate([tsr_t1, False]):.3f}")
    print(f"  CMR macro = {aggregate_candidate_match_rate([cmr_t1, 0.0]):.3f}")

    tsr_t1_name = task_success(returned_t1, gold_t1, mode="name_only")
    cmr_t1_name = candidate_match_rate(returned_t1, gold_t1, k=5, mode="name_only")
    print(f"  TSR name_only (t1) = {tsr_t1_name}   CMR name_only (t1) = {cmr_t1_name:.3f}"
          f"   (name-only also credits the URL-mismatch entry -> 3 matched / K=5)")
    print(f"  SR (WebArena) = {success_rate([True, True, False]):.3f}")
    print(f"  by-domain = {macro_average_by_domain({'medical': [0.8, 0.6], 'travel': [0.5]})}")

    print("\n" + "=" * 70)
    print("Efficiency — PR / Sanitization Latency")
    print("=" * 70)
    print(f"  PR (single task, 500->200 tokens) = {payload_reduction(500, 200):.1f}%")
    print(f"  PR (aggregate) = {aggregate_payload_reduction([(500, 200), (800, 400)]):.1f}%")
    print(f"  Latency stats = {aggregate_latency([0.12, 0.09, 0.15, 0.11])}")
