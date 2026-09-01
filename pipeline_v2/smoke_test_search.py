"""
pipeline_v2/smoke_test_search.py

Real-time smoke test of CLM web-search tool access (llm/cloud_router.py)
across all three providers. Sends N sample cloud queries (from
task_generated/cloud_queries.json) to each provider with search enabled,
and records the returned candidates: name, address, phone, website —
plus the actual grounding source URLs each provider's search tool
retrieved, independent of what the model chose to print.

Not part of the pipeline — throwaway diagnostic, like test_cloud_search.py.
Makes real, billed API calls.

Usage:
    uv run python -m pipeline_v2.smoke_test_search
    uv run python -m pipeline_v2.smoke_test_search --n-queries 5 --providers openai claude gemini
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # pipeline_v2/
sys.path.insert(0, str(_HERE))

from llm.cloud_router import CloudLLM

_QUERIES_FILE = _HERE / "task_generated" / "cloud_queries.json"
_OUT_JSON = _HERE / "smoke_test_search_results.json"
_OUT_TXT = _HERE / "smoke_test_search_results.txt"

_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to a web search tool. "
    "Use web search to find real, current local service providers matching "
    "the request — do not rely on prior/parametric knowledge alone, and do "
    "not invent providers. Only recommend providers supported by your "
    "search results. "
    "Return a numbered list of up to 5 providers. "
    "For each provider include exactly: name, address, phone, website. "
    "Format each entry as:\n"
    "1. <Name>\n   Address: <address>\n   Phone: <phone>\n   Website: <url>\n"
)

_NUM_RE = re.compile(r'^\d+[.)]\s*\*{0,2}(.+?)\*{0,2}\s*$')
_PHONE_RE = re.compile(r'(\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4})')
_ADDR_RE = re.compile(
    r'(\d+\s+\w[\w\s]+(?:St|Ave|Rd|Blvd|Dr|Ln|Way|Pkwy|Plaza|Ct|Circle|Sq)[\w\s,]*)',
    re.I,
)
_URL_RE = re.compile(r'(https?://[^\s)>\]]+)')


def parse_providers(text: str) -> list:
    """Numbered-list parser extended with a website field."""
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

    return providers[:5]


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-time CLM search smoke test.")
    ap.add_argument("--n-queries", type=int, default=5, help="How many sample cloud queries to test")
    ap.add_argument("--providers", nargs="+", default=["openai", "claude", "gemini"])
    args = ap.parse_args()

    all_records = json.loads(_QUERIES_FILE.read_text())
    # One query per distinct seed (v0 only) for task diversity in the sample.
    seen_seeds = set()
    sample = []
    for r in all_records:
        if r["seed_id"] in seen_seeds:
            continue
        seen_seeds.add(r["seed_id"])
        sample.append(r)
        if len(sample) >= args.n_queries:
            break

    print(f"Sampled {len(sample)} queries x {len(args.providers)} providers = "
          f"{len(sample) * len(args.providers)} real API calls.\n")

    results = []
    with _OUT_TXT.open("w") as txt_f:
        for qi, rec in enumerate(sample):
            for provider in args.providers:
                print(f"[{qi + 1}/{len(sample)}] {rec['seed_id']} v{rec['variant_id']} "
                      f"x {provider}...", end=" ", flush=True)

                try:
                    cloud = CloudLLM(provider=provider, enable_search=True)
                    messages = [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": rec["cloud_query"]},
                    ]
                    text, in_tok, out_tok = cloud.chat_with_usage(messages)
                    meta = cloud.last_search_meta
                    parsed = parse_providers(text)
                    error = None
                except Exception as e:
                    text, meta, parsed = "", {}, []
                    in_tok = out_tok = 0
                    error = str(e)

                record = {
                    "seed_id": rec["seed_id"],
                    "variant_id": rec["variant_id"],
                    "provider": provider,
                    "model": getattr(cloud, "model", None) if error is None else None,
                    "search_used": meta.get("search_used"),
                    "search_call_count": meta.get("search_call_count"),
                    "search_queries": meta.get("search_queries"),
                    "sources": meta.get("sources"),
                    "tokens_in": in_tok,
                    "tokens_out": out_tok,
                    "providers_parsed": parsed,
                    "raw_response": text,
                    "error": error,
                }
                results.append(record)
                _OUT_JSON.write_text(json.dumps(results, indent=2, default=str))

                txt_f.write("=" * 78 + "\n")
                txt_f.write(f"{rec['seed_id']} v{rec['variant_id']}  x  {provider}"
                             f"  (model={record['model']})\n")
                txt_f.write("=" * 78 + "\n")
                txt_f.write(f"QUERY SENT:\n{rec['cloud_query']}\n\n")
                if error:
                    txt_f.write(f"ERROR: {error}\n\n")
                else:
                    txt_f.write(f"search_used={meta.get('search_used')}  "
                                f"search_calls={meta.get('search_call_count')}\n\n")
                    txt_f.write("PARSED CANDIDATES:\n")
                    if not parsed:
                        txt_f.write("  (none parsed)\n")
                    for i, p in enumerate(parsed, 1):
                        txt_f.write(
                            f"  {i}. {p['name']}\n"
                            f"     Address: {p['address']}\n"
                            f"     Phone:   {p['phone']}\n"
                            f"     Website: {p['website']}\n"
                        )
                    txt_f.write("\nSEARCH SOURCES (grounding, independent of model's printed text):\n")
                    sources = meta.get("sources") or []
                    if not sources:
                        txt_f.write("  (none)\n")
                    for s in sources:
                        txt_f.write(f"  - {s}\n")
                txt_f.write("\n")
                txt_f.flush()

                print("error" if error else f"ok ({len(parsed)} parsed)")

    print(f"\nSaved:\n  {_OUT_JSON}\n  {_OUT_TXT}")


if __name__ == "__main__":
    main()
