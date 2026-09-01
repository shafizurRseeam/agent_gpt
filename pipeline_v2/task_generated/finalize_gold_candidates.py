"""
pipeline_v2/task_generated/finalize_gold_candidates.py

Builds an INTERIM gold candidate set (exactly K=5 per task, fewer only
where the pooled draft itself has less than 5) from
gold_candidates_draft.json, via balanced random sampling across OpenAI-
and Gemini-sourced candidates. This is NOT the paper's manually-verified
gold set — it exists to unblock running TSR/CMR end-to-end while the real
manual verification pass (official site / authoritative directory per
task) is still pending. Treat any metric computed against this file as
provisional.

Selection priority per task, filling up to 5 slots:
  1. Any candidate already marked verified=true in the draft (present if
     a manual pass has partially started).
  2. Candidates corroborated by BOTH OpenAI and Gemini (highest
     automated confidence, cheapest to trust).
  3. Remaining slots: random balanced fill, alternating between
     OpenAI-only and Gemini-only candidates (seeded, reproducible) — so
     the interim set isn't skewed toward whichever provider happened to
     return more results for a given task.

Does not mutate gold_candidates_draft.json or its `verified` flags —
purely a derived, re-runnable view. Re-run any time after manually
editing the draft to pull in newly-verified entries.

Usage:
    uv run python -m pipeline_v2.task_generated.finalize_gold_candidates
    uv run python -m pipeline_v2.task_generated.finalize_gold_candidates --seed 7
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple

_HERE = Path(__file__).resolve().parent
_DRAFT = _HERE / "gold_candidates_draft.json"
_OUT_JSON = _HERE / "gold_candidates_interim.json"
_OUT_TXT = _HERE / "gold_candidates_interim.txt"

K = 5


def pick_five(candidates: list, rng: random.Random) -> Tuple[List[dict], bool]:
    """Returns (chosen candidates, is_short). Candidates with no URL are
    excluded up front — under the paper's matching rule an unresolved URL
    can never match anything, so such an entry would be a dead gold slot,
    not a usable one."""
    candidates  = [c for c in candidates if c.get("url", "").strip()]
    verified    = [c for c in candidates if c.get("verified")]
    both        = [c for c in candidates if not c.get("verified") and len(c["sources"]) == 2]
    openai_only = [c for c in candidates if not c.get("verified") and c["sources"] == ["openai"]]
    gemini_only = [c for c in candidates if not c.get("verified") and c["sources"] == ["gemini"]]

    rng.shuffle(both)
    rng.shuffle(openai_only)
    rng.shuffle(gemini_only)

    chosen = list(verified) + list(both)

    i = j = 0
    turn_openai = True
    while len(chosen) < K and (i < len(openai_only) or j < len(gemini_only)):
        if turn_openai and i < len(openai_only):
            chosen.append(openai_only[i]); i += 1
        elif not turn_openai and j < len(gemini_only):
            chosen.append(gemini_only[j]); j += 1
        elif i < len(openai_only):
            chosen.append(openai_only[i]); i += 1
        elif j < len(gemini_only):
            chosen.append(gemini_only[j]); j += 1
        turn_openai = not turn_openai

    is_short = len(chosen) < K
    return chosen[:K], is_short


def main() -> None:
    ap = argparse.ArgumentParser(description="Finalize an interim K=5 gold set via balanced random sampling.")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed (default 42, for reproducibility)")
    ap.add_argument("--draft", default=str(_DRAFT))
    ap.add_argument("--out-json", default=str(_OUT_JSON))
    ap.add_argument("--out-txt", default=str(_OUT_TXT))
    args = ap.parse_args()

    draft = json.loads(Path(args.draft).read_text())
    rng = random.Random(args.seed)

    results = []
    short_tasks = []

    for r in draft:
        chosen, is_short = pick_five(r["candidates"], rng)
        results.append({
            "seed_id":    r["seed_id"],
            "variant_id": r["variant_id"],
            "domain":     r.get("domain"),
            "prompt":     r["prompt"],
            "gold":       chosen,
        })
        if is_short:
            short_tasks.append(f"{r['seed_id']} v{r['variant_id']} ({len(chosen)}/{K})")

    Path(args.out_json).write_text(json.dumps(results, indent=2))

    with Path(args.out_txt).open("w") as f:
        for r in results:
            f.write("=" * 78 + "\n")
            f.write(f"{r['seed_id']} v{r['variant_id']}  ({r['domain']})\n")
            f.write("=" * 78 + "\n")
            f.write(f"TASK: {r['prompt']}\n\n")
            f.write(f"INTERIM GOLD ({len(r['gold'])} of {K}) — NOT manually verified:\n")
            for idx, c in enumerate(r["gold"], 1):
                tag = "BOTH" if len(c["sources"]) == 2 else c["sources"][0].upper()
                vtag = " [VERIFIED]" if c.get("verified") else ""
                f.write(f"  {idx}. [{tag}]{vtag} {c['name']}\n     URL: {c['url']}\n")
            f.write("\n")

    print(f"Wrote {len(results)} task gold sets (K={K}) to:\n  {args.out_json}\n  {args.out_txt}")
    if short_tasks:
        print(f"\n{len(short_tasks)} tasks have FEWER than {K} candidates available (pooled draft was short):")
        for s in short_tasks:
            print(f"  - {s}")
    print("\nThis is an INTERIM gold set (randomly sampled, unverified) — treat any "
          "TSR/CMR computed against it as provisional until you manually verify entries "
          "in gold_candidates_draft.json and re-run this script.")


if __name__ == "__main__":
    main()
