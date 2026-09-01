"""
pipeline_v2/task_generated/build_gold_candidates.py

Automated DRAFT gold candidate set (G_t) builder for the 100 medical_booking
tasks. Cross-corroborates OpenAI and Gemini web search per task so no
single evaluated CLM's own search index determines gold-set membership —
scoring a CLM against a gold set built solely from its own search results
would inflate that CLM's TSR/CMR for free. Candidates found by BOTH
providers are marked high-confidence; single-source candidates are flagged
for extra scrutiny. Claude is excluded from discovery (it does not invoke
its search tool on these queries — see smoke_test_search.py results) but
can still be evaluated as a CLM later; excluding it from discovery does not
bias G_t toward itself.

Dedup uses the exact same normalize_name()/normalize_url() logic as
evaluation/metrics.py's candidate matching, so gold-set construction and
later scoring apply identical candidate identity.

THIS IS A DRAFT ONLY. Every entry still needs manual verification (official
site / authoritative directory: exists, operating, matches task
constraints) per the paper's gold-set methodology before being trusted as
G_t — this script accelerates the research, it does not replace the
verification step.

Usage:
    uv run python -m pipeline_v2.task_generated.build_gold_candidates
    uv run python -m pipeline_v2.task_generated.build_gold_candidates --limit 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # pipeline_v2/task_generated/
_ROOT = _HERE.parent                              # pipeline_v2/
sys.path.insert(0, str(_ROOT))

from llm.cloud_router import CloudLLM
from smoke_test_search import parse_providers, _SYSTEM_PROMPT
from evaluation.metrics import normalize_name, normalize_url

_QUERIES_FILE = _HERE / "cloud_queries.json"
_OUT_JSON = _HERE / "gold_candidates_draft.json"
_OUT_TXT = _HERE / "gold_candidates_draft.txt"

_SOURCES = ["openai", "gemini"]


def _dedupe_key(c: dict):
    """(normalized name, normalized url) — matches evaluation/metrics.py's
    candidate identity. Unresolved URL -> None, never merges with anything
    (kept as its own entry, same "unresolved URLs are not matches" rule)."""
    n = normalize_name(c.get("name"))
    u = normalize_url(c.get("website") or c.get("url"))
    if not u:
        return None
    return (n, u)


def merge_candidates(per_source: dict) -> list:
    """per_source: {"openai": [candidate,...], "gemini": [...]}. Returns a
    pooled, deduped list annotated with which source(s) found each
    candidate, sorted so both-source (high-confidence) candidates come
    first."""
    pool = {}
    singles = []

    for source, candidates in per_source.items():
        for c in candidates:
            record = {
                "name":    c.get("name", ""),
                "address": c.get("address", ""),
                "phone":   c.get("phone", ""),
                "url":     c.get("website") or c.get("url") or "",
                "sources": [source],
            }
            key = _dedupe_key(c)
            if key is None:
                singles.append(record)
                continue
            if key in pool:
                existing = pool[key]
                if source not in existing["sources"]:
                    existing["sources"].append(source)
                if not existing["address"] and record["address"]:
                    existing["address"] = record["address"]
                if not existing["phone"] and record["phone"]:
                    existing["phone"] = record["phone"]
            else:
                pool[key] = record

    merged = list(pool.values()) + singles
    merged.sort(key=lambda r: -len(r["sources"]))
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a draft cross-corroborated gold candidate set.")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N tasks")
    ap.add_argument("--out-json", default=str(_OUT_JSON))
    ap.add_argument("--out-txt", default=str(_OUT_TXT))
    args = ap.parse_args()

    tasks = json.loads(_QUERIES_FILE.read_text())
    if args.limit:
        tasks = tasks[: args.limit]

    print(f"Building draft gold candidates for {len(tasks)} tasks x {len(_SOURCES)} sources "
          f"= {len(tasks) * len(_SOURCES)} real API calls...\n")

    clients = {s: CloudLLM(provider=s, enable_search=True) for s in _SOURCES}

    results = []
    out_json_path = Path(args.out_json)
    out_txt_path = Path(args.out_txt)

    with out_txt_path.open("w") as txt_f:
        for i, t in enumerate(tasks):
            print(f"[{i + 1}/{len(tasks)}] {t['seed_id']} v{t['variant_id']}...", end=" ", flush=True)

            per_source = {}
            for source in _SOURCES:
                try:
                    messages = [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": t["cloud_query"]},
                    ]
                    text, _, _ = clients[source].chat_with_usage(messages)
                    per_source[source] = parse_providers(text)
                except Exception as e:
                    per_source[source] = []
                    print(f"[{source} ERROR: {e}]", end=" ")

            merged = merge_candidates(per_source)

            record = {
                "seed_id":    t["seed_id"],
                "variant_id": t["variant_id"],
                "domain":     t.get("domain"),
                "prompt":     t["prompt"],
                "candidates": [{**c, "verified": False, "notes": ""} for c in merged],
            }
            results.append(record)
            out_json_path.write_text(json.dumps(results, indent=2))

            both = sum(1 for c in merged if len(c["sources"]) == 2)
            print(f"done. ({len(merged)} pooled, {both} corroborated by both)")

            txt_f.write("=" * 78 + "\n")
            txt_f.write(f"{t['seed_id']} v{t['variant_id']}  ({t.get('domain')})\n")
            txt_f.write("=" * 78 + "\n")
            txt_f.write(f"TASK: {t['prompt']}\n\n")
            txt_f.write("DRAFT CANDIDATES (unverified — cross-check before trusting as gold):\n")
            for idx, c in enumerate(merged, 1):
                tag = "BOTH" if len(c["sources"]) == 2 else c["sources"][0].upper()
                txt_f.write(
                    f"  {idx}. [{tag}] {c['name']}\n"
                    f"     Address: {c['address']}\n"
                    f"     Phone:   {c['phone']}\n"
                    f"     URL:     {c['url']}\n"
                )
            txt_f.write("\n")
            txt_f.flush()

    print(f"\nSaved {len(results)} task records to:\n  {out_json_path}\n  {out_txt_path}")
    print("\nNEXT STEP: manually verify each candidate (official site / authoritative "
          "directory: exists, operating, matches task constraints). Keep up to 5 "
          "confirmed candidates per task, set verified=true, delete/replace the rest.")


if __name__ == "__main__":
    main()
