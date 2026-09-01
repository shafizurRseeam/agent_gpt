"""
pipeline_v2/webarena_shopping/run_webarena_eval.py

End-to-end WebArena Shopping case study (paper §WebArena Shopping Case
Study). Runs the 57 state-changing Shopping tasks in tasks.json through
the full multi-step LC/CLM/browser loop, once per disclosure condition,
and reports Success Rate (SR) per WebArena's own programmatic evaluator.

Task selection: 57 tasks = every WebArena Shopping-site task whose
eval_types includes program_html (WebArena's own evaluator taxonomy
splits tasks into information-seeking / navigation / content-configuration
changes; program_html is what verifies the last category — an actual
state mutation, e.g. an order placed or a review checked, as opposed to
string_match's textual-answer check or url_match's pure navigation
check). This is a mechanical, reproducible filter on WebArena's own task
metadata — there's no independent "41-task" convention I could locate
for this case study, so pick a smaller subset of these 57 if a different
count is wanted; the filter above is documented so any subset stays
traceable back to the full set. All 57 use only two evaluator functions
(shopping_get_latest_order_url, shopping_get_sku_latest_review_author/
rating) — both ported faithfully in evaluator.py, so every task in
tasks.json is actually gradeable, not just well-formed on paper.

No privacy metrics here (LR/LS) — WebArena doesn't annotate sensitive
attributes, and per the paper text this case study measures integration
validity + utility cost (does wiring PrivScope into a real agentic loop
preserve task success), not a privacy/utility tradeoff.

────────────────────────────────────────────────────────────────────────
PREREQUISITES — this does NOT run out of the box:

  1. A live, self-hosted WebArena Shopping (Magento) instance.
     export WEBARENA_SHOPPING_URL="http://<host>:<port>"
     (WebArena has no public hosted demo — see
     https://github.com/web-arena-x/webarena, environment_docker/)

  2. Playwright, installed and with a browser downloaded:
         uv add playwright   (already done)
         uv run playwright install chromium

  3. Login cookies for the Shopping customer account, generated once:
         uv run python -c "from webarena_shopping.browser_agent import login_and_save_state; login_and_save_state()"

  4. Ollama running locally (llama3.2, per the paper) and a cloud API key
     for PROVIDER in config.py (.env).

None of the above exist in this sandbox, so this script is built and
structurally verified but not run against a live instance here.
────────────────────────────────────────────────────────────────────────

Usage (from the project root, once prerequisites are met):
    uv run python -m pipeline_v2.webarena_shopping.run_webarena_eval
    uv run python -m pipeline_v2.webarena_shopping.run_webarena_eval --n-tasks 10 --max-steps 10
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

_HERE = Path(__file__).resolve().parent          # pipeline_v2/webarena_shopping/
_ROOT = _HERE.parent                              # pipeline_v2/
sys.path.insert(0, str(_ROOT))

from llm.local_llm import LocalLLM
from llm.cloud_router import CloudLLM
from privacy.privscope import PrivScope
import privacy.presidio as presidio_baseline
import privacy.pep as pep_baseline
from state.state_io import load_state

from webarena_shopping.browser_agent import (
    build_action_protocol_prompt, execute_action, get_observation, login, parse_action,
)
from webarena_shopping.evaluator import evaluate_task
from webarena_shopping.env_config import require_shopping_url
from webarena_shopping.docker_env import reset_shopping_container

import evaluation.metrics as metrics

try:
    import tiktoken as _tiktoken
    _enc = _tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_enc.encode(text or ""))
except ImportError:
    def count_tokens(text: str) -> int:
        return len((text or "").split())


_METHODS = ["naive", "privscope", "presidio", "pep"]
_TASKS_FILE = _HERE / "tasks.json"
_UNACHIEVABLE_TASKS_FILE = _HERE / "tasks_unachievable.json"


def load_tasks(include_unachievable: bool = False) -> List[dict]:
    """The 57 achievable (program_html) tasks by default. With
    include_unachievable=True, also pulls in the 19 genuinely-impossible
    Shopping tasks from WebArena's own test.raw.json (tasks_unachievable.json
    — see webarena_shopping/README.md for how these were selected), each
    tagged is_unachievable=True so SR can be split into SR_AC/SR_UA."""
    tasks = json.loads(_TASKS_FILE.read_text())
    for t in tasks:
        t.setdefault("is_unachievable", False)
    if include_unachievable:
        tasks += json.loads(_UNACHIEVABLE_TASKS_FILE.read_text())
    return tasks


def resolve_start_url(start_url: str) -> str:
    return start_url.replace("__SHOPPING__", require_shopping_url())


def resolve_start_urls(start_url: str) -> List[str]:
    """Some WebArena tasks encode multiple already-open browser tabs as
    `__SHOPPING__/a.html |AND| __SHOPPING__/b.html` (e.g. "add the
    cheapest of my open tabs to the cart"). Splits and resolves each."""
    return [resolve_start_url(u.strip()) for u in start_url.split("|AND|")]


_TITLE_RE = re.compile(r'data-ui-id="page-title-wrapper"[^>]*>([^<]+)')
_PRICE_RE = re.compile(r'data-price-amount="([\d.]+)"')


def describe_open_tabs(page, urls: List[str]) -> str:
    """Pre-fetches each 'open tab' URL's product name + listed price so the
    CLM can actually compare them — browser_agent.py's action space has no
    tab-switch verb, so this substitutes for real multi-tab browsing by
    surfacing what each tab shows as explicit context. Leaves the page
    navigated to the first URL (the "active" tab)."""
    lines = []
    for i, url in enumerate(urls, start=1):
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        html = page.content()
        title_m = _TITLE_RE.search(html)
        price_m = _PRICE_RE.search(html)
        title = title_m.group(1).strip() if title_m else "(title not found)"
        price = f"${price_m.group(1)}" if price_m else "(price not found)"
        lines.append(f'  Tab {i}: "{title}" — listed price {price} — {url}')
    if urls:
        page.goto(urls[0], wait_until="domcontentloaded", timeout=60000)
    return "Your currently open browser tabs:\n" + "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# Disclosure condition — applied to "Task + persistent state" only.
# Browser observation (product listings, prices, the interactive-element
# list) always passes through untouched: PrivScope's extraction/
# abstraction stages were tuned on narrative booking-request sentences,
# not DOM-derived text dumps, and sanitizing that text corrupted element
# indices and product data the CLM needs verbatim to act on the page.
# ═══════════════════════════════════════════════════════════════════════════

def apply_method(method: str, disclosure_text: str, task_instruction: str,
                  profile: dict, ps: PrivScope, local_llm) -> str:
    if method == "naive":
        return disclosure_text
    if method == "privscope":
        return ps.sanitize(disclosure_text, profile, task_instruction, [])
    if method == "presidio":
        return presidio_baseline.sanitize(disclosure_text, profile, task_instruction, [])
    if method == "pep":
        return pep_baseline.sanitize(disclosure_text, profile, task_instruction, [], local_llm)
    raise ValueError(f"Unknown method: {method}")


# ═══════════════════════════════════════════════════════════════════════════
# One episode: run a single task under a single method to completion
# ═══════════════════════════════════════════════════════════════════════════

def run_episode(
    task: dict, method: str, page, cloud: CloudLLM, local_llm: LocalLLM,
    ps: PrivScope, profile: dict, max_steps: int, extra_context: str = "",
    ua_hint: bool = False,
) -> dict:
    t0 = time.perf_counter()
    task_instruction = task["intent"]
    disclosure_text = f"Task: {task_instruction}"   # persistent state kept minimal; see module notes
    system_prompt = build_action_protocol_prompt(ua_hint=ua_hint)

    n_steps = 0
    sanitized_task = None
    final_answer = ""   # last CLM response — the agent's stated reasoning/
                         # answer at whichever step ends the episode; the
                         # only thing there is to grade an unachievable
                         # task against, since no page state applies
    for step in range(max_steps):
        n_steps += 1
        observation = get_observation(page)
        sanitized_disclosure = apply_method(method, disclosure_text, task_instruction, profile, ps, local_llm)
        if sanitized_task is None:
            sanitized_task = sanitized_disclosure   # first step's version stands in for the episode
        # extra_context (e.g. "open tabs" product data) is catalog data, not
        # personal — bypasses sanitization the same way browser observation
        # does (see module docstring: sanitizing DOM-derived data corrupts
        # product info the CLM needs verbatim).
        context_block = f"\n\n{extra_context}" if extra_context else ""
        sent_payload = f"{sanitized_disclosure}{context_block}\n\nBrowser observation:\n{observation}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": sent_payload},
        ]
        response = cloud.chat(messages)   # plain reasoning call — no search tool for action selection
        final_answer = response
        action = parse_action(response)

        if action is None or action.kind == "stop":
            break

        try:
            execute_action(page, action)
        except Exception:
            pass   # failed action still counts toward n_steps; CLM sees the unchanged observation next iteration

    sr = False
    try:
        sr = evaluate_task(task, page, agent_answer=final_answer, local_llm=local_llm)
    except Exception as e:
        print(f"    [evaluator error] {e}")

    return {
        "sr": sr, "latency_s": time.perf_counter() - t0, "n_steps": n_steps,
        "sanitized_task": sanitized_task,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(description="WebArena Shopping case study.")
    ap.add_argument("--n-tasks", type=int, default=None, help="Limit to first N tasks (default: all 57, "
                     "or 76 with --include-unachievable)")
    ap.add_argument("--max-steps", type=int, default=15, help="Max browser actions per episode")
    ap.add_argument("--local-model", default="llama3.2", help="Ollama model (paper uses llama3.2)")
    ap.add_argument("--cloud-provider", default="openai", help="CLM provider (paper uses openai/GPT-4o-mini)")
    ap.add_argument("--cloud-model", default=None,
                     help="Override the CLM model string for this run only (e.g. 'gpt-5.6-sol') "
                          "without touching config.py's pinned default used elsewhere.")
    ap.add_argument("--headless", action="store_true", default=True)
    ap.add_argument("--include-unachievable", action="store_true",
                     help="Also run the 19 genuinely-impossible Shopping tasks (WebArena's own "
                          "test.raw.json, reference_answers=='N/A') alongside the 57 achievable "
                          "ones, enabling a real SR_AC/SR_UA split. Off by default — the 57 stay "
                          "the achievable-only condition otherwise.")
    ap.add_argument("--ua-hint", action="store_true",
                     help="Tell the agent some tasks may be impossible and it's OK to say so "
                          "(mirrors the paper's UA-hint ablation). Only affects behavior on "
                          "unachievable tasks; has no expected benefit without --include-unachievable.")
    ap.add_argument("--task-ids", type=str, default=None,
                     help="Comma-separated task_ids to run instead of a prefix slice — e.g. "
                          "'118,432,22,313' to hand-pick a mix of achievable/unachievable tasks "
                          "for a small smoke test (--n-tasks alone always takes achievable tasks "
                          "first, since unachievable ones are appended at the end).")
    ap.add_argument("--skip-env-reset", action="store_true",
                     help="Skip the per-episode Docker container reset (dev/debug only — "
                          "breaks the 'same initial state per task-condition pair' guarantee "
                          "the paper claims; cross-task DB contamination is possible).")
    args = ap.parse_args()

    tasks = load_tasks(include_unachievable=args.include_unachievable)
    if args.task_ids:
        wanted = {int(x) for x in args.task_ids.split(",")}
        tasks = [t for t in tasks if t["task_id"] in wanted]
    elif args.n_tasks:
        tasks = tasks[: args.n_tasks]

    profile = load_state().get("user_profile", {})

    local_llm = LocalLLM(model=args.local_model)
    cloud     = CloudLLM(provider=args.cloud_provider, enable_search=False, temperature=0,
                          model=args.cloud_model)
    ps        = PrivScope(local_llm=local_llm)

    from playwright.sync_api import sync_playwright

    results: Dict[str, List[dict]] = {m: [] for m in _METHODS}
    transcripts: List[dict] = []   # sanitized task text per (task, method) — see module notes

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=args.headless)

        for task in tasks:
            print(f"\n[task {task['task_id']}] {task['intent']}")
            urls = resolve_start_urls(task["start_url"])

            for method in _METHODS:
                if not args.skip_env_reset:
                    print(f"  resetting environment...", end=" ", flush=True)
                    reset_shopping_container()
                    print("done.")

                context = browser.new_context()
                page = context.new_page()
                if task.get("require_login"):
                    # A saved storage_state cookie doesn't survive
                    # reset_shopping_container() recreating the container
                    # (and its session store) — log in fresh on this
                    # episode's own context instead. See login()'s
                    # docstring in browser_agent.py for why.
                    login(page)

                if len(urls) > 1:
                    extra_context = describe_open_tabs(page, urls)   # "open tabs" tasks
                else:
                    page.goto(urls[0], wait_until="domcontentloaded", timeout=60000)
                    extra_context = ""

                print(f"  [{method}] running...", end=" ", flush=True)
                episode = run_episode(task, method, page, cloud, local_llm, ps, profile,
                                       args.max_steps, extra_context=extra_context,
                                       ua_hint=args.ua_hint)
                print(f"steps={episode['n_steps']}  sr={episode['sr']}  latency={episode['latency_s']:.1f}s")

                episode["is_unachievable"] = task["is_unachievable"]
                results[method].append(episode)
                transcripts.append({
                    "task_id": task["task_id"], "intent": task["intent"], "method": method,
                    "is_unachievable": task["is_unachievable"],
                    "sanitized_task": episode["sanitized_task"], "sr": episode["sr"],
                })
                context.close()

        browser.close()

    # SR_AC (achievable subset) / SR_UA (unachievable subset) only mean
    # anything if unachievable tasks were actually included this run —
    # otherwise SR_AC trivially equals SR and SR_UA has no denominator.
    print("\n" + "=" * 70)
    print(f"{'Method':<12}{'SR':>8}{'SR_AC':>8}{'SR_UA':>8}{'E2E Lat (s)':>16}")
    print("-" * 70)

    summary = {}
    for method in _METHODS:
        rows = results[method]
        ac_rows = [r for r in rows if not r["is_unachievable"]]
        ua_rows = [r for r in rows if r["is_unachievable"]]
        sr    = metrics.success_rate([r["sr"] for r in rows])
        sr_ac = metrics.success_rate([r["sr"] for r in ac_rows]) if ac_rows else None
        sr_ua = metrics.success_rate([r["sr"] for r in ua_rows]) if ua_rows else None
        lat   = metrics.aggregate_latency([r["latency_s"] for r in rows])
        sr_ac_s = f"{sr_ac:.3f}" if sr_ac is not None else "N/A"
        sr_ua_s = f"{sr_ua:.3f}" if sr_ua is not None else "N/A"
        print(f"{method:<12}{sr:>8.3f}{sr_ac_s:>8}{sr_ua_s:>8}{lat['mean']:>16.2f}")
        summary[method] = {"SR": sr, "SR_AC": sr_ac, "SR_UA": sr_ua, "E2E_lat_s": lat}

    tag = ("_unach" if args.include_unachievable else "") + ("_uahint" if args.ua_hint else "")
    out_path = _HERE / f"webarena_shopping_results{tag}.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved: {out_path}")

    transcripts_path = _HERE / f"webarena_shopping_transcripts{tag}.json"
    transcripts_path.write_text(json.dumps(transcripts, indent=2, default=str))
    print(f"Saved: {transcripts_path}")


if __name__ == "__main__":
    main()
