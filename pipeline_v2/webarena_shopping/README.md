# WebArena Shopping Case Study

Real WebArena state-changing Shopping tasks (`tasks.json` — 57 tasks).

## Task selection: why 57, not 41

No established "41-task WebArena Shopping subset" convention turned up in
a search, so this uses a mechanical, reproducible filter on WebArena's
own task metadata instead of an arbitrary cut: every Shopping-site task
whose `eval_types` includes `program_html`. WebArena's own evaluator
taxonomy splits into information-seeking (`string_match` — a textual
answer), navigation (`url_match` — reached the right page), and
content/configuration changes (`program_html` — an actual state
mutation: order placed, review present, etc.). `program_html` is what
verifies the last category, which is what "state-changing" means here.

Breakdown of the 187 Shopping-only tasks in WebArena's `test.raw.json`:

| eval_types | count |
|---|---|
| `string_match` only | 88 |
| `program_html` only | 47 |
| `url_match` only | 42 |
| `program_html` + `url_match` | 10 |

`tasks.json` = the 57 (`program_html` present). If you want a smaller
count (e.g. to match "41" from a draft note, or for cost/time reasons),
take any subset of these 57 — the filter is documented so it stays
traceable back to the full set either way.

All 57 are gradeable with WebArena's real evaluator logic: only two
evaluator functions are used across the whole set
(`shopping_get_latest_order_url`, `shopping_get_sku_latest_review_author`
/ `_rating`), both ported faithfully in `evaluator.py`.

## Prerequisites before this can actually run

1. A live, self-hosted WebArena Shopping (Magento) instance —
   `export WEBARENA_SHOPPING_URL="http://localhost:7770"` (or wherever
   you're running it). WebArena has no public hosted demo; see
   https://github.com/web-arena-x/webarena, `environment_docker/`.
   `docker load --input shopping_final_0712.tar` then
   `uv run python -m pipeline_v2.webarena_shopping.docker_env setup`
   (one-time — builds the clean `shopping_configured` snapshot image
   `reset_shopping_container()` recreates from before every episode).
2. `uv add playwright && uv run playwright install chromium`
3. Login cookies, generated once against your live instance:
   `uv run python -c "from webarena_shopping.browser_agent import login_and_save_state; login_and_save_state()"`

None of this exists in the sandbox this was built in, so the pipeline is
structurally verified (imports, task filtering, evaluator logic ported
from WebArena's own code) but has not been run against a live instance.

## Environment reset

"The environment is reset to the same initial state before each
task-condition pair" (paper text) is implemented literally:
`run_webarena_eval.py` calls `reset_shopping_container()` — destroy +
recreate the Shopping container from the clean snapshot — before every
single (task, method) episode, not just a fresh browser session. This
matters because all 57 tasks share one live, mutable database; a
state-changing task run earlier would otherwise leave visible
side-effects for a later task (e.g. a placed order showing up when a
different task checks "my most recent order"). `--skip-env-reset` exists
for local dev/debugging only — it breaks this guarantee.

## Metrics

Per the paper text: only **Success Rate (SR)** — the fraction of tasks
WebArena's own programmatic evaluator marks complete — plus end-to-end
latency. No privacy metrics (LR/LS) for this case study; WebArena doesn't
annotate sensitive attributes, and the point of this case study is
integration validity + utility cost (does wiring PrivScope into a real
agentic loop preserve task success), not a privacy/utility tradeoff.

## Disclosure condition scope

The disclosure condition is applied to `"Task: <instruction>"` only — the
browser observation (product listings, prices, the numbered
interactive-element list) always passes through untouched. PrivScope's
extraction/abstraction stages were tuned on narrative booking-request
sentences; earlier testing showed sanitizing DOM-derived observation text
corrupted element indices and product data the CLM needs verbatim to act
on the page — an artifact of payload shape, not a genuine privacy/utility
signal.

## What's real vs. what's newly written here

- `tasks.json` — real WebArena task data, byte-identical to their config.
- `evaluator.py` — real WebArena evaluator logic (HTMLContentEvaluator +
  the three evaluator helper functions this task set needs), ported to
  avoid pulling in WebArena's full dependency tree.
- `browser_agent.py` — **not** WebArena's own browser_env. A smaller,
  purpose-built observation/action scheme (numbered interactive elements,
  a 4-verb action DSL) written for this project. Real Playwright
  automation either way — not a stub.
- `run_webarena_eval.py` — new orchestration wiring the above into
  PrivScope's LC/CLM loop and `evaluation/metrics.py`.
