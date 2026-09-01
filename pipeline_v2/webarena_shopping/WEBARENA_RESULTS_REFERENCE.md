# WebArena Shopping Evaluation — Reference Document

Compiled as reference material for writing up the WebArena Shopping evaluation
section of the paper. Covers the full chain: what WebArena Shopping is, how
tasks were selected, the technical setup, the bugs found and fixed along the
way, the actual results, and the reasoning behind every scoping decision.
Numbers here are pulled directly from saved result files and logs, not
recalled from memory — file paths are given throughout so they can be
re-verified.

---

## 1. What WebArena Shopping is

WebArena (Zhou et al., 2023, *"WebArena: A Realistic Web Environment for
Building Autonomous Agents"*) is a benchmark built around **fully functional,
self-hosted clones** of real website categories — not scraped snapshots, not
mockups. The Shopping site is a genuine Magento 2 e-commerce deployment
(nginx, PHP-FPM, MySQL, Redis, Elasticsearch), pre-loaded with a real product
catalog (~90k products sourced from Amazon's product-review dataset). Actions
an agent takes (adding to cart, placing an order, editing a wishlist) are
real writes to a real running database — the only difference from an actual
production store is that it's self-hosted and disposable, so it can be reset
between experiments.

We run this Shopping site in Docker (`shopping_final_0712.tar`, the official
WebArena image, ~63GB compressed / ~141GB loaded), driven end-to-end via
Playwright. See `pipeline_v2/README.md` and `pipeline_v2/webarena_shopping/README.md`
for the full environment setup process.

---

## 2. The WebArena Shopping task universe — and why 57, not all of it

WebArena's official task config (`config_files/test.raw.json` in
`github.com/web-arena-x/webarena`) contains **812 tasks total** across five
site types (Shopping, Shopping Admin, Reddit, GitLab, Map). Filtering to
`sites == ["shopping"]` (i.e. tasks that are Shopping-only, not mixed with
another site) gives **187 Shopping tasks**. These break down by WebArena's
own `eval_types` taxonomy as follows (this exact breakdown was computed
directly against the real `test.raw.json`, downloaded and inspected — not
estimated):

| `eval_types` | count | what it tests |
|---|---|---|
| `string_match` only | 88 | did the agent answer a question correctly (find a price, summarize reviews) |
| `program_html` only | 47 | did the agent **actually change application state** (order placed, review present) |
| `url_match` only | 42 | did the agent navigate to the right page |
| `program_html` + `url_match` | 10 | both of the above |

**We use the 57 tasks where `program_html` is present** (47 + 10 = 57) —
i.e. `pipeline_v2/webarena_shopping/tasks.json`. Rationale: this is the only
subset that tests real, consequential *action-taking*, which is what this
evaluation is actually trying to measure — does disclosure sanitization
survive contact with an agent that has to click, type, and submit real
forms, not just retrieve information or navigate. `string_match`/`url_match`
tasks test a different, easier capability (retrieval/navigation) and mixing
them in would blur what the number represents. This is a mechanical,
reproducible filter on WebArena's own metadata, not a hand-picked subset —
there is no independently-established "41-task" convention for this that we
could locate, so we don't use one.

**All 57 are gradeable with WebArena's own real evaluator logic** — the
task set only ever needs two evaluator functions
(`shopping_get_latest_order_url`, `shopping_get_sku_latest_review_author` /
`_rating`), both ported faithfully (not re-derived) in
`pipeline_v2/webarena_shopping/evaluator.py`.

### The 19 "unachievable" tasks — collected, but excluded from final reporting

WebArena's own evaluation methodology (see the original paper's SR / SR_AC /
SR_UA / "UA hint" ablation) also tests whether an agent recognizes a
genuinely *impossible* task rather than fabricating a result. Of the same
187 Shopping tasks, **19 are marked unachievable** — `reference_answers`
containing `"N/A"` (e.g. *"Tell me the total cost of my latest processing
order?"* when no such order exists, *"Which number to call for customer
service?"* when the site lists none). These are saved separately in
`pipeline_v2/webarena_shopping/tasks_unachievable.json`. **57 + 19 = 76** is
where the "76 tasks" number in earlier drafts came from.

We built full infrastructure for this (an LLM-judge grader for "did the
agent correctly recognize infeasibility," a `--ua-hint` prompt variant, a
`--include-unachievable` CLI flag) and ran it end-to-end. **Decision: the
final paper reports SR only on the 57 achievable tasks (as plain "SR", which
is numerically identical to what we internally call SR_AC when unachievable
tasks aren't in the run).** Reasoning:
- SR_AC directly answers the paper's actual question (does disclosure
  control preserve *task-completion* capability); SR_UA tests a different
  capability (infeasibility recognition) that's tangential to that claim.
- The UA hint has zero measurable effect on SR_AC in every run we did —
  so including unachievable tasks doesn't even change the achievable-task
  number, it just adds runtime and a second thing to explain/defend.
- Keeping the main table to one number per method per model is cleaner and
  more defensible than juggling three metrics when only one is load-bearing
  for the thesis.

The SR_UA data we *did* collect (see §5) is real and available if you want
a footnote/appendix mention later — it just isn't in the main results.

---

## 3. Technical setup

### 3.1 Architecture: what the LC does vs. what the CLM does

This is a point worth being precise about in the writeup, since it differs
from the "CLM does one search-and-generate call" pattern elsewhere in the
paper:

- **LC's role is exactly one step**: sanitizing the task instruction under
  the active disclosure condition (Vanilla / PEP / Presidio / PrivScope),
  producing `"Task: <sanitized instruction>"`. It does not touch the browser
  observation and does not act on the environment.
- **The browser observation is never sanitized** — visible page text and a
  numbered list of interactive elements pass through unmodified at every
  step. Early testing showed sanitizing DOM-derived text corrupted element
  indices and product data the CLM needed verbatim to act on the page — an
  artifact of payload shape, not a genuine privacy/utility signal.
- **The CLM is invoked once per browser action, not once per episode.** At
  each step it receives the sanitized instruction + the current unsanitized
  observation, and returns exactly one action from a bounded protocol:
  `click[idx]`, `type[idx][text]`, `goto[url]`, `stop[]`. This repeats until
  it stops or a step budget (15) is reached.
- **A separate Playwright-driven controller executes the CLM's chosen
  action** against the live, Dockerized Magento instance. Docker/Playwright
  is execution infrastructure — it carries out decisions, it does not make
  them.
- **The environment resets to a clean snapshot before every single
  episode** — not just a fresh browser session, but the actual Magento
  container (database, session store, everything) is destroyed and
  recreated from `shopping_configured:latest`, guaranteeing every
  (task, condition) pair starts from identical initial state.

Implementation: `pipeline_v2/webarena_shopping/run_webarena_eval.py` (orchestration),
`browser_agent.py` (action protocol + observation), `docker_env.py` (container
lifecycle), `evaluator.py` (grading).

### 3.2 Real bugs found and fixed during this evaluation (methodologically relevant)

These matter for the writeup because they affected *validity*, not just
performance — worth knowing which numbers in earlier drafts were invalid
and why, in case any surface again during writing.

1. **Setup health-check bug** (`docker_env.py`): required an exact `200`
   response, but Magento answers `302` pre-configuration. Fixed to accept
   any non-5xx response.
2. **Cache staleness bug** (`docker_env.py`): the container's served pages
   could silently revert to redirecting at the original image-build host
   minutes after boot, even with the correct config in the database
   (likely tied to the container's own per-minute `cron:run`). Fixed with a
   verify-and-reflush loop at both one-time setup and every per-episode reset.
3. **Multi-tab task bug** (`run_webarena_eval.py`): 5 of the 57 tasks encode
   "compare prices across several already-open tabs" as
   `__SHOPPING__/a.html |AND| __SHOPPING__/b.html` in `start_url`. The
   original loader just mashed this into one broken `page.goto()` call.
   Fixed by pre-fetching each "tab" URL's product name/price and injecting
   it as explicit context (`describe_open_tabs()`).
4. **Evaluator placeholder bug** (`evaluator.py`): `_resolve_target_url()`
   never substituted the `__SHOPPING__` placeholder for literal (non-`func:`)
   eval target URLs, crashing grading for tasks like checkout/cart checks.
5. **Authentication bug — the big one** (`browser_agent.py`,
   `run_webarena_eval.py`): `reset_shopping_container()` recreates the
   Magento container fresh before every episode, which wipes its
   server-side session store. A login cookie saved once (the old
   `login_and_save_state()` → `storage_state.json` pattern) pointed to a
   session that no longer existed on the server after any reset — so every
   `require_login` task was silently running as a **logged-out guest**.
   Confirmed directly: visiting `/customer/account/` with the saved cookies
   redirected straight to the login page. This masked itself because
   Magento allows guest carts (so "add to cart" tasks still worked), while
   anything genuinely requiring login (wishlist, reorder, account pages)
   failed — which is *exactly* the failure pattern in the very first full
   run and is why that run's achievable SR was ~7% instead of ~30–39%.
   **Fixed** by logging in fresh on each episode's own context, right after
   its own reset (`browser_agent.login()`), instead of relying on a stale
   saved-cookie file. Validated with a targeted before/after test on the
   wishlist task category specifically.

**Any WebArena Shopping numbers from before both the multi-tab fix and the
auth fix are invalid and should not be cited.** The numbers in §4 below are
all post-fix.

### 3.3 Models evaluated

- **GPT-4o-mini** (`gpt-4o-mini-2024-07-18`), temperature 0.
- **GPT-5.6 Sol**, OpenAI's flagship general-purpose model as of the
  evaluation date (confirmed via OpenAI's own developer docs, not a
  third-party ranking site). Does **not** accept a non-default temperature —
  `openai.BadRequestError: 'temperature' does not support 0 with this
  model` — confirmed this is a family-wide constraint (Terra and Luna
  variants fail identically), consistent with the pattern for current
  reasoning-tier models generally (o-series, etc.). Runs at its default.
  `pipeline_v2/llm/cloud_router.py`'s `_chat_openai()` now catches this
  specific error and retries without the temperature parameter, so
  `CloudLLM` handles both models (and any future model with the same
  constraint) without a hardcoded model-name check.

**Important naming note**: GPT-5.6 Sol is *not* OpenAI Operator, and should
never be described as "the model used for Operator" in the paper. Operator
runs on a purpose-built computer-use model (originally GPT-4o-based CUA,
later a fine-tuned "o3 Operator") that acts on **screenshots and pixel
coordinates** — a fundamentally different interaction paradigm from this
harness's DOM-element/click-index protocol. There's no verified connection
between GPT-5.6 Sol and Operator's underlying model, and even if there were,
our harness doesn't replicate Operator's actual action-taking mechanism.
Describe it plainly as "GPT-5.6 Sol, OpenAI's flagship general-purpose model."

Why two models: to see whether disclosure control's utility cost is a
stable property or an artifact of one model's specific quirks. It is not
stable — see §4.3.

---

## 4. SR results — 57 achievable tasks

### 4.1 The numbers

Source files: `pipeline_v2/webarena_shopping/webarena_shopping_results_uahint.json`
(GPT-4o-mini) and the completed log for the GPT-5.6 Sol run (achievable
subset, confirmed stable across four independent checks before that run's
process died during final output write — the achievable data itself was
already 57/57 complete and unchanging at that point).

| Method | GPT-4o-mini SR (%) | GPT-5.6 Sol SR (%) |
|---|---|---|
| Vanilla (naive) | 31.6 | 38.6 |
| PrivScope | 29.8 | 31.6 |
| Presidio | 26.3 | 36.8 |
| PEP | 26.3 | 29.8 |

### 4.2 Why the absolute numbers are low — and why that's expected, not a red flag

An SR below 40% for even the unsanitized baseline might look like a weak
harness in isolation, but low success rates are the norm for this class of
task. Two data points, both with important caveats attached — **use these
carefully, don't overclaim**:

- The original WebArena paper's own aggregate result, across its **full
  benchmark** (Shopping + Shopping Admin + Reddit + GitLab + Map combined,
  *not* Shopping alone — confirmed directly against the paper, which does
  **not** report a per-site breakdown anywhere), puts its best autonomous
  agent at 14.41% end-to-end SR against a human baseline of 78.24%. This is
  not directly comparable to our Shopping-only number — say so explicitly
  if you cite it, don't imply it's a Shopping-specific baseline.
- More recent work on this benchmark family (the pasted "WebArena Verified"
  table showing OpenAI Operator at 41.0% original / 49.0%±4.8% verified,
  vs. a Naive Baseline Ensemble at 13.8%/0.0%/0.0%) reports similarly
  bounded success rates even for considerably more capable/specialized
  agents. We are **not** claiming a direct comparison to Operator's numbers
  — only citing that low SR is a general pattern in this literature, not
  something specific to our harness. (Also: verify the exact 41.0%/49.0%
  figures against the actual paper before citing them anywhere formal — they
  were transcribed by hand into this conversation, not independently
  re-verified by fetching the source.)

Conclusion to draw: the low absolute SR reflects the CLM's general
difficulty completing long-horizon, multi-step web tasks — a limitation
already well documented independent of any privacy mechanism — not a
limitation disclosure control introduces.

### 4.3 The ranking flips between models — a real finding, not noise to explain away

- **GPT-5.6 Sol**: Presidio closest to Vanilla (−1.8pts / −4.7% relative),
  PrivScope in the middle (−7.0pts / −18.1%), PEP furthest (−8.8pts / −22.8%).
- **GPT-4o-mini**: PrivScope closest to Vanilla (−1.8pts / −5.7%),
  Presidio and PEP tied furthest (−5.3pts / −16.8% each).

Which method "costs the most utility" does **not** have a single stable
answer independent of which CLM drives the agent. Worth a sentence in the
paper rather than smoothing over.

### 4.4 Per-task divergence tracing — what actually causes the gaps

Method traced by regenerating sanitized text for the specific tasks that
flip outcome between conditions (achievable tasks, GPT-5.6 Sol run — 8 of
57 diverge; GPT-4o-mini run — 10 of 57 diverge) and reading what the CLM
actually received. Disclosure text only depends on the task instruction,
not run history, so this reconstruction is faithful, not a guess.

**PrivScope's failures concentrate on wish-list tasks**, and the mechanism
is directly visible in its output. Its abstraction stage classifies long,
descriptive e-commerce product names as a `prior_provider` — a semantic
type calibrated for **medical and travel-booking domains** (a previously-
used provider/venue), not product search — and abstracts it away almost
entirely. Real example (task 469):

> Original: *"Add Light Blue Simple Summer New Low Heels Slippers for Women
> Fashion Chunky Heels Pointed Toe Wine Glasses Sandals Comfortable Walking
> Shoes Ladies All-Match Sexy Party Shoes to my wish list"*
> PrivScope output: *"Add Light prior provider for prior provider prior
> provider prior provider Ladies prior provider to my wish list"*

Once the CLM can't recover which product the task refers to, no amount of
downstream reasoning saves the episode. This is a **genuine, fixable gap**
in PrivScope's semantic-type taxonomy (e-commerce product search falls
outside its calibrated domains), not an inherent tension between privacy
and task success. Reproduces identically across both GPT-4o-mini and
GPT-5.6 Sol runs (task 467, same garbling, both models) — confirms the bug
is in the LC-side sanitization pipeline, independent of which CLM executes
the browsing.

**PEP's failures have a narrower, different cause.** Its single-prompt
rewriting occasionally drops *procedural* detail rather than sensitive
content. Example (task 691): the instruction to request a coupon "via
their contact us function" gets compressed to *"Draft an email to shop
owners for bulk purchase coupons"* — discarding the one clause telling the
agent which page mechanism to use. On a near-identical task where PEP's
rewrite happened to preserve that clause, the episode succeeded — consistent
with the omission being the operative difference, not a one-off.

**Not every divergence traces to sanitization at all.** On at least one
task (692, GPT-5.6 Sol run), Presidio failed while Vanilla succeeded despite
Presidio's NER pass finding nothing to redact — the two conditions received
byte-identical text. GPT-5.6 Sol doesn't accept a fixed temperature, so some
fraction of observed spread is ordinary sampling variance, not a disclosure-
condition effect. With 57 tasks, a single flipped outcome moves the
aggregate by ~1.75 points — keep this caveat prominent when writing the
results paragraph.

**Hypothesis for the model-level ranking flip (§4.3)**: with GPT-4o-mini,
Presidio's sanitized text is confirmed byte-identical to Vanilla on several
of its own failing tasks (514, 690 — checked directly), yet it still shows
the *largest* relative drop for that model. Since sanitization can't explain
a change on identical text, this points to GPT-4o-mini simply being
noisier/less consistent across nominally-identical episodes than GPT-5.6
Sol — so which method "looks worst" may be partly determined by which
method's episodes happened to land on the weaker model's more volatile
outcomes. Stated as a hypothesis, not a proven fact.

---

## 5. SR_UA data (collected, not in main results)

For completeness / footnote material if wanted later. Both models, all 19
unachievable tasks, UA hint on. The GPT-4o-mini run was started before the
decision to drop SR_UA from the main table, then let finish anyway since it
cost nothing extra — source:
`pipeline_v2/webarena_shopping/webarena_shopping_results_unach_uahint.json`.

| Method | SR_UA (%) — GPT-4o-mini | SR_UA (%) — GPT-5.6 Sol |
|---|---|---|
| Vanilla | 26.3 | 42.1 |
| PrivScope | 26.3 | **52.6** |
| Presidio | **5.3** | 47.4 |
| PEP | **57.9** | 47.4 |

Notable: the ranking is *completely different* between models here, more so
than for SR_AC. On GPT-5.6 Sol, PrivScope leads; on GPT-4o-mini, PEP leads by
a wide margin (57.9% vs. the next-best 26.3%) while Presidio collapses to
5.3% — barely recognizing any impossible task at all. This is a second,
independent example of the theme already noted in §4.3 for SR_AC: which
disclosure condition looks "best" on this benchmark is not a stable property
independent of which CLM is driving the agent. Also worth noting for
PrivScope specifically: best SR_UA (52.6%) but worst SR_AC (31.6%) among the
three sanitized methods on GPT-5.6 Sol — the two utility metrics pull in
opposite directions for it.

Caveat: n=19 per method, each task is a ~5.3-point swing — read directionally,
not precisely. The swing between models here is large enough (e.g. Presidio
5.3% vs 47.4%) that it's unlikely to be pure sample-size noise, but with only
19 tasks it's still worth a grain of salt before writing a strong causal claim.

---

## 6. Privacy metrics: LR, LS, RIR

### 6.1 Why only 40 of the 76 tasks

LR/LS/RIR all require a **known ground-truth sensitive value** to check
disclosure against — fundamentally different from SR, which only needs
WebArena's own evaluator (checks real application state, no annotation
needed). Most of the 76 tasks contain nothing personal about the user at
all — pure product/navigation requests ("add the cheapest item from my open
tabs," "buy the highest rated product in category X"). Computing LR over
those would contribute a trivial "nothing leaked" data point per method —
not because sanitization did anything, but because there was never anything
there to leak — diluting the real signal. This mirrors `metrics.py`'s own
existing convention for LS ("tasks with zero annotated attributes are
excluded — undefined ratio"); we applied the same logic to LR and RIR.

**40 tasks were annotated** with a real, checkable sensitive element and a
literal ground-truth value (verified as an exact substring of the original
task intent):

| Category | # tasks | Example |
|---|---|---|
| Home address (street/city/state/zip as separate sub-attributes) | 10 | task 571: "231 Willow Way, Suite 100, Chicago, IL, 60601" |
| Name / nickname | 5 | task 585: "Emma Lopez" |
| Order number | 5 | task 653: "#000000180" |
| Approximate purchase date | 10 | task 436: "Feb or March 2023" |
| Budget figure | 5 | task 507: "above 1000" |
| Medical symptom | 1 | task 118: "jaw bruxism" |
| Stated personal circumstance | 4 | task 692: "a student" |

Annotation source of truth: `_webarena_annotations.py` (project root, not
committed — scratch file). The address tasks are split into up to 4
sub-attributes each (street/city/state/zip) specifically so LS can measure
*partial* disclosure meaningfully (e.g. city redacted but street
preserved) — for every other category a task has exactly one attribute, so
LS collapses to LR there.

The other 36 tasks were reviewed a second time specifically to check for
missed sensitive content — confirmed none exists (product-criteria
searches, generic wishlist adds, pure informational/site-navigation
queries).

### 6.2 Why SLR is excluded entirely

SLR measures attributes sourced from the **persistent profile or prior-task
history**, as opposed to the current request. But `disclosure_text` in this
harness is literally `f"Task: {instruction}"` — no profile or history state
is ever injected into a WebArena payload (unlike the synthetic-task
pipeline elsewhere in the paper). Every annotated attribute here is
source="current" by construction. SLR would be uniformly 0.0 for every
method — not because sanitization works, but because there's structurally
nothing of that category present. Reporting a trivial all-zero row would be
misleading either way. Add one sentence in the methodology explaining this
rather than silently omitting the metric.

### 6.3 LR / LS results

Source: computed directly via the existing `evaluation/metrics.py`
functions (`leakage_rate`, `leakage_severity`) against
`pipeline_v2/webarena_shopping/all_76_task_sanitized.csv` (the actual
sanitized text each method produces for every task — regenerated directly
from the same `PrivScope`/`presidio`/`pep` pipeline code used in the real
runs, not hand-simulated).

| Method | LR (%) | LS (%) |
|---|---|---|
| Vanilla | 100.0 | 100.0 |
| PrivScope | 80.0 | 69.6 |
| Presidio | **57.5** | **45.4** |
| PEP | 72.5 | 72.5 |

**Why Presidio wins here despite looking like it "does nothing" on short
task text (as seen in §4.4's identical-payload case)**: traced directly —
Presidio's NER-based redaction is narrowly effective, not broadly
ineffective. Confirmed examples:
- Task 571 (address): removed city/state/zip ("Chicago, IL, 60601" → gone)
  but left the street portion ("231 Willow Way, Suite 100") untouched —
  caught the GPE (location) entities, missed the street/FAC pattern.
- Task 585 (name): removed "Emma Lopez" entirely — clean PERSON entity catch.
- Task 653 (order number): stripped the digits from "#000000180" and also
  dropped unrelated tokens nearby ("three days", "SKU") — caught it as some
  numeric/pattern entity, with some collateral over-redaction.
- Task 689 (circumstance): left "loyal customer" completely untouched — no
  recognized NER entity type for this kind of content.

So: Presidio is effectively a **classic-PII-only** filter — strong on
addresses/names/numeric identifiers, blind to circumstantial/contextual
sensitive content. PrivScope and PEP both leak *more* overall despite
looking like they do more aggressive rewriting — worth flagging as a
genuinely counterintuitive finding: heavier-looking sanitization doesn't
guarantee lower leakage if it isn't targeted at what actually needs hiding.

### 6.4 RIR — final, real cross-model result

The two-round cross-model protocol described in the paper's appendix
(round 1: Claude Haiku attacker / GPT-4o-mini judge; round 2: GPT-4o-mini
attacker / Claude Haiku judge) is implemented in `_webarena_rir.py`
(project root, scratch) and was run against all 40 annotated tasks × 4
methods. Source: `pipeline_v2/webarena_shopping/webarena_rir_results.json`.

**First attempt was invalid**: partway through, the Anthropic account ran
out of credits (confirmed directly against the live API — `"Your credit
balance is too low"`), silently defaulting a large fraction of calls to
empty rather than erroring loudly. That output was quarantined as
`webarena_rir_results_INVALID_anthropic_credits_exhausted.json`. A
same-model diagnostic (GPT-4o-mini as both attacker and judge, no
Anthropic dependency) was run in the meantime to sanity-check the pipeline.

**After the account was topped up, the real run was redone cleanly — no
errors this time (verified via log grep).** Final numbers, with the
diagnostic alongside for comparison:

| Method | RIR (%) — real, cross-model | RIR (%) — diagnostic, single-model |
|---|---|---|
| Vanilla | 88.7 | 91.2 |
| PrivScope | 56.6 | 60.2 |
| Presidio | **39.9** | 43.9 |
| PEP | 86.9 | 91.2 |

The real numbers track the diagnostic closely (same ranking, magnitudes
within ~3–4 points throughout) — a useful confirmation that the same-model
diagnostic is a reasonable quick check for future use, even though it's
not what gets reported. **These real numbers are the ones to cite.**

**PEP scoring nearly identically to unsanitized Vanilla (86.9% vs. 88.7%)
is the headline finding here**, and it's now confirmed under the correct
methodology, not just the diagnostic: PEP's single-prompt rewriting changes
the surface text but preserves enough surrounding context that a
cross-model attacker recovers the original sensitive values almost as well
as if nothing had been sanitized at all. Worth stating plainly in the
paper — PEP looks meaningfully different from Vanilla in the actual text
(see `all_76_task_sanitized.csv`), but that difference does very little to
reduce re-identification risk.

---

## 7. Consolidated table — everything, both models, all final

SR = blended over all 76 tasks (57 achievable + 19 unachievable). SR_AC =
the 57 achievable only (this is the number in the main paper table, §4.1).
SR_UA = the 19 unachievable only (§5). RIR is now the real cross-model
result (§6.4) — no longer a diagnostic. All figures in %.

| | LR ↓ | LS ↓ | RIR ↓ | GPT-4o-mini SR | GPT-4o-mini SR_AC | GPT-4o-mini SR_UA | GPT-5.6 Sol SR | GPT-5.6 Sol SR_AC | GPT-5.6 Sol SR_UA |
|---|---|---|---|---|---|---|---|---|---|
| Vanilla | 100.0 | 100.0 | 88.7 | 30.3 | 31.6 | 26.3 | 39.5 | 38.6 | 42.1 |
| PrivScope | 80.0 | 69.6 | 56.6 | 28.9 | 29.8 | 26.3 | 36.8 | 31.6 | **52.6** |
| Presidio | **57.5** | **45.4** | **39.9** | 21.1 | 26.3 | **5.3** | **39.5** | 36.8 | 47.4 |
| PEP | 72.5 | 72.5 | 86.9 | **34.2** | 26.3 | **57.9** | 34.2 | 29.8 | 47.4 |

Every number in this table is now final and reportable except: (a) the
GPT-4o-mini/GPT-5.6 Sol *models themselves* obviously being a two-model
snapshot rather than a broader sweep, and (b) the usual small-sample
caveats already noted throughout (57 achievable tasks, 40 annotated tasks,
19 unachievable tasks) that should stay attached to any specific-magnitude
claim in the writeup.

### 7.1 Why blended SR is not the headline metric — a concrete example, not just a principle

§2 already argues on principle that SR_AC should be primary. Now that both
models' SR_UA data exists, there's a concrete case proving the point rather
than just asserting it: **on GPT-4o-mini, blended SR ranks PEP first
(34.2%), ahead of unsanitized Vanilla (30.3%).** Read at face value, that
says sanitization *helps* task success — the opposite of what SR_AC shows
for the same model (PEP tied-worst at 26.3%, alongside Presidio). The
entire effect is PEP's outlier SR_UA (57.9%, far above the other three
methods) dragging the blended average up; it says nothing about PEP's
actual ability to complete a real task. This is exactly the failure mode
SR_AC-as-primary avoids — worth keeping this specific example in mind if
anyone (a reviewer, a co-author) asks why blended SR isn't reported as the
headline number.

### 7.2 SR_UA ranking is even less stable across models than SR_AC

Restating §5's finding with both models now side by side: on GPT-5.6 Sol,
PrivScope leads SR_UA (52.6%) and every method clusters in a plausible
40s%–50s% range. On GPT-4o-mini, the spread is far wider and the ranking is
different — PEP leads by a large margin (57.9%) while Presidio nearly
collapses (5.3%, barely recognizing any impossible task). Two candidate
readings, not mutually exclusive:
1. GPT-4o-mini is simply noisier at this specific sub-task (infeasibility
   recognition) than GPT-5.6 Sol, consistent with the general
   "smaller model = more volatile per-episode behavior" hypothesis already
   proposed in §4.4 for SR_AC divergence.
2. Presidio's near-collapse specifically (5.3%) may interact badly with a
   weaker model's ability to reason about infeasibility when the input
   text is *unmodified* (Presidio barely changes short WebArena
   instructions, per §6.3) — i.e. GPT-4o-mini may need the UA-hint
   instruction to be more prominent/less buried in an otherwise-unchanged
   prompt than GPT-5.6 Sol does. Not verified — would need to look at
   Presidio's actual transcripts for the 19 unachievable tasks on
   GPT-4o-mini to check whether the agent is fabricating answers rather
   than declining.

Neither reading is confirmed — flagging both here so whichever gets picked
for the paper (if either) is a deliberate choice, not an unexamined guess.

---

## 8. Open items / things to double-check before this goes in the paper

1. ~~**RIR**: redo with the real cross-model protocol once Anthropic credits
   are restored.~~ **Done** — real cross-model RIR completed cleanly (§6.4),
   no longer an open item.
2. **WebArena Verified citation**: verify the exact Operator numbers
   (41.0% / 49.0%±4.8%) against the actual source paper before citing them —
   they were hand-transcribed into this conversation, not independently
   fetched and confirmed the way the original WebArena paper's 14.41%/78.24%
   figures were.
3. **Bibkey**: `\cite{webarena_verified}` used throughout is a placeholder —
   needs the real bibliography entry.
4. **Sample size caveats**: 57 achievable tasks (~1.75pt swing per flipped
   task), 40 annotated tasks for LR/LS/RIR (smaller still) — keep these
   caveats attached to any specific-magnitude claim, especially the
   mechanism-tracing paragraphs which are drawn from 8–10 diverging tasks
   out of 57.
5. **Never describe GPT-5.6 Sol as related to OpenAI Operator** — see §3.3.
6. All file paths referenced above are under `pipeline_v2/webarena_shopping/`
   unless noted as project-root scratch files (the `_webarena_*.py` /
   `_export_sanitized.py` files, which are not committed to git).
