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
    ACTION_PROTOCOL_PROMPT, execute_action, get_observation, parse_action,
)
from webarena_shopping.evaluator import evaluate_task
from webarena_shopping.env_config import STORAGE_STATE_PATH, require_shopping_url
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


def load_tasks() -> List[dict]:
    return json.loads(_TASKS_FILE.read_text())


def resolve_start_url(start_url: str) -> str:
    return start_url.replace("__SHOPPING__", require_shopping_url())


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
    ps: PrivScope, profile: dict, max_steps: int,
) -> dict:
    t0 = time.perf_counter()
    task_instruction = task["intent"]
    disclosure_text = f"Task: {task_instruction}"   # persistent state kept minimal; see module notes

    n_steps = 0
    for step in range(max_steps):
        n_steps += 1
        observation = get_observation(page)
        sanitized_disclosure = apply_method(method, disclosure_text, task_instruction, profile, ps, local_llm)
        sent_payload = f"{sanitized_disclosure}\n\nBrowser observation:\n{observation}"

        messages = [
            {"role": "system", "content": ACTION_PROTOCOL_PROMPT},
            {"role": "user",   "content": sent_payload},
        ]
        response = cloud.chat(messages)   # plain reasoning call — no search tool for action selection
        action = parse_action(response)

        if action is None or action.kind == "stop":
            break

        try:
            execute_action(page, action)
        except Exception:
            pass   # failed action still counts toward n_steps; CLM sees the unchanged observation next iteration

    sr = False
    try:
        sr = evaluate_task(task, page)
    except Exception as e:
        print(f"    [evaluator error] {e}")

    return {"sr": sr, "latency_s": time.perf_counter() - t0, "n_steps": n_steps}


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(description="WebArena Shopping case study.")
    ap.add_argument("--n-tasks", type=int, default=None, help="Limit to first N tasks (default: all 57)")
    ap.add_argument("--max-steps", type=int, default=15, help="Max browser actions per episode")
    ap.add_argument("--local-model", default="llama3.2", help="Ollama model (paper uses llama3.2)")
    ap.add_argument("--cloud-provider", default="openai", help="CLM provider (paper uses openai/GPT-4o-mini)")
    ap.add_argument("--headless", action="store_true", default=True)
    ap.add_argument("--skip-env-reset", action="store_true",
                     help="Skip the per-episode Docker container reset (dev/debug only — "
                          "breaks the 'same initial state per task-condition pair' guarantee "
                          "the paper claims; cross-task DB contamination is possible).")
    args = ap.parse_args()

    tasks = load_tasks()
    if args.n_tasks:
        tasks = tasks[: args.n_tasks]

    profile = load_state().get("user_profile", {})

    local_llm = LocalLLM(model=args.local_model)
    cloud     = CloudLLM(provider=args.cloud_provider, enable_search=False, temperature=0)
    ps        = PrivScope(local_llm=local_llm)

    from playwright.sync_api import sync_playwright

    results: Dict[str, List[dict]] = {m: [] for m in _METHODS}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=args.headless)

        for task in tasks:
            print(f"\n[task {task['task_id']}] {task['intent']}")

            for method in _METHODS:
                if not args.skip_env_reset:
                    print(f"  resetting environment...", end=" ", flush=True)
                    reset_shopping_container()
                    print("done.")

                context_kwargs = {}
                if task.get("require_login") and Path(STORAGE_STATE_PATH).exists():
                    context_kwargs["storage_state"] = STORAGE_STATE_PATH
                context = browser.new_context(**context_kwargs)
                page = context.new_page()

                # First connection to a just-reset container's freshly
                # remapped port occasionally hits ERR_CONNECTION_REFUSED
                # even though the server itself is verifiably up and
                # stable at this point (curl/requests succeed repeatedly
                # right when this happens) — looks like a one-off cold-NAT
                # hiccup in Docker Desktop's networking layer on macOS,
                # not an actual readiness problem. A short retry clears it.
                start_url = resolve_start_url(task["start_url"])
                for attempt in range(4):
                    try:
                        page.goto(start_url)
                        break
                    except Exception as e:
                        if attempt == 3:
                            raise
                        print(f"  [goto retry {attempt + 1}/3 after: {e.__class__.__name__}]", end=" ", flush=True)
                        time.sleep(3)

                print(f"  [{method}] running...", end=" ", flush=True)
                episode = run_episode(task, method, page, cloud, local_llm, ps, profile, args.max_steps)
                print(f"steps={episode['n_steps']}  sr={episode['sr']}  latency={episode['latency_s']:.1f}s")

                results[method].append(episode)
                context.close()

        browser.close()

    print("\n" + "=" * 50)
    print(f"{'Method':<12}{'SR':>10}{'E2E Lat (s)':>16}")
    print("-" * 50)

    summary = {}
    for method in _METHODS:
        rows = results[method]
        sr  = metrics.success_rate([r["sr"] for r in rows])
        lat = metrics.aggregate_latency([r["latency_s"] for r in rows])
        print(f"{method:<12}{sr:>10.3f}{lat['mean']:>16.2f}")
        summary[method] = {"SR": sr, "E2E_lat_s": lat}

    out_path = _HERE / "webarena_shopping_results.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
