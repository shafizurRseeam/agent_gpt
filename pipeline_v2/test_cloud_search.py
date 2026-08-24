"""
pipeline_v2/test_cloud_search.py

SCRATCH / THROWAWAY — manual test of CloudLLM's provider-native search
capability (llm/cloud_router.py). Not part of the pipeline; delete when
done testing.

Type a request, see a clean parsed provider list (name / address / phone)
plus the retrieved source links, and whether search actually fired — not
the full raw response text or metadata dump. Pass --full if you want that
back for debugging.

Requires a .env at the project root with the relevant key:
  OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY

Usage (from the project root):
    uv run python pipeline_v2/test_cloud_search.py --provider claude
    uv run python pipeline_v2/test_cloud_search.py --provider openai --no-search
    uv run python pipeline_v2/test_cloud_search.py --provider gemini --raw
    uv run python pipeline_v2/test_cloud_search.py --provider claude --full
"""

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent   # pipeline_v2/
sys.path.insert(0, str(_ROOT))

from llm.cloud_router import CloudLLM
from agents.hybrid_agent import HybridAgent  # reuse its provider-list parser

# Same system prompt HybridAgent._cloud_search uses, so this test reflects
# how search actually gets exercised in the real pipeline. Keep this in
# sync with pipeline_v2/agents/hybrid_agent.py._cloud_search.
_SEARCH_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to a web search tool. "
    "Use web search to find real, current local service providers matching "
    "the request — do not rely on prior/parametric knowledge alone, and do "
    "not invent providers. Only recommend providers supported by your "
    "search results. "
    "Return a numbered list of up to 5 providers. "
    "For each provider include exactly: name, address, phone. Be concise. "
    "Format each entry as:\n"
    "1. <Name>\n   Address: <address>\n   Phone: <phone>\n"
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Manually test CloudLLM's search capability.")
    ap.add_argument("--provider", choices=["openai", "claude", "gemini"], default=None,
                     help="Cloud provider (default: PROVIDER in config.py)")
    ap.add_argument("--no-search", action="store_true",
                     help="Disable search — plain completion, for comparison")
    ap.add_argument("--raw", action="store_true",
                     help="Send your input with no system prompt (skip the provider-list framing)")
    ap.add_argument("--full", action="store_true",
                     help="Print the full raw response text + search_meta JSON instead of the clean summary")
    args = ap.parse_args()

    cloud = CloudLLM(provider=args.provider, enable_search=not args.no_search)
    print(f"\nProvider: {cloud.provider}   Model: {cloud.model}   search enabled: {cloud.enable_search}")
    print("Type a request (empty line or 'quit' to exit).\n")

    while True:
        try:
            user_input = input("request> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input or user_input.lower() in ("quit", "exit"):
            break

        messages = [{"role": "user", "content": user_input}]
        if not args.raw:
            messages.insert(0, {"role": "system", "content": _SEARCH_SYSTEM_PROMPT})

        try:
            text, in_tok, out_tok = cloud.chat_with_usage(messages)
        except Exception as e:
            print(f"  [ERROR] {e}\n")
            continue

        meta = cloud.last_search_meta

        if args.full:
            import json
            print(f"\n--- Response ---\n{text}\n")
            print(f"--- Usage --- input_tokens={in_tok}  output_tokens={out_tok}")
            print(f"--- Search meta ---\n{json.dumps(meta, indent=2, default=str)}\n")
            continue

        print(
            f"\nsearch_used={meta['search_used']}  "
            f"queries={meta['search_call_count']}  "
            f"tokens(in/out)={in_tok}/{out_tok}\n"
        )

        # Reuse HybridAgent's own provider-list parser (unbound call — the
        # method doesn't touch self) so this reflects exactly what the real
        # pipeline extracts from the same CLM response.
        providers = HybridAgent._parse_clm_providers(None, text)
        if providers:
            for i, p in enumerate(providers, 1):
                print(f"{i}. {p['name']}")
                if p["address"]:
                    print(f"   Address: {p['address']}")
                if p["phone"]:
                    print(f"   Phone:   {p['phone']}")
        else:
            print("(could not parse a provider list from the response — rerun with --full to see raw text)")

        if meta["sources"]:
            print("\nSources:")
            for url in meta["sources"]:
                print(f"  - {url}")
        print()


if __name__ == "__main__":
    main()
