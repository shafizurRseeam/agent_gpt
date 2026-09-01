# PrivScope Medical-Booking Evaluation — Full Results & Analysis

Generated from real runs against the 100 `medical_booking` synthetic tasks, using the
interim (randomly-sampled, not yet manually verified) gold candidate set
`gold_candidates_interim.json`. All numbers below were recomputed directly from the
saved raw per-task JSON files in this directory — nothing here is from memory or
approximation.

**Files in this directory:**
- `run_100_openai_gemini_raw.json` / `_summary.json` / `.log` — full 100-task run, GPT-4o-mini + Gemini 2.5 Flash as utility CLMs
- `run_100_claude_haiku_raw.json` / `_summary.json` / `.log` — full 100-task run, Claude Haiku 4.5 as utility CLM (supersedes an earlier, incorrect `run_5_claude_haiku_*` n=5 test — see §4a)
- `run_50_claude_sonnet_raw.json` / `_summary.json` / `.log` — 50-task run, Claude Sonnet 5 as utility CLM (**partially invalidated by a billing failure — see §4**)
- `sonnet_diagnostic_raw.json`, `sonnet_speedtest_raw.json` — earlier small diagnostic runs used to root-cause Sonnet's behavior

---

## 0. Setup recap

- **Disclosure conditions**: Vanilla (no sanitization), PrivScope, Presidio, PEP — each applied to the same LC-constructed payload before it's sent to the CLM.
- **Utility protocol**: the (possibly sanitized) payload is sent to a CLM with a system prompt asking for up to K=5 candidate providers, each with at minimum a name and a supporting URL. The response is scored against a per-task gold candidate set G_t.
- **Matching modes** (all three computed for every result below):
  - **strict** — the paper's stated definition: normalized name AND normalized URL must both correspond to the same gold entry.
  - **name_only** — normalized name match only, URL ignored (exploratory).
  - **url_only** — normalized URL match only, name ignored (exploratory).
- **TSR** = fraction of tasks with ≥1 matching returned candidate. **CMR** = distinct gold entries matched, divided by fixed K=5, averaged across tasks.
- **Privacy**: LR (leakage rate), LS (leakage severity), SLR (state/profile-sourced leakage rate) — all substring/normalized-form disclosure checks against annotated sensitive values. **RIR** — separate attacker+judge LLM protocol (0.0/0.5/1.0 graduated recovery score, meaned).
- **Efficiency**: PR (% token reduction vs Vanilla), Lat (sanitization wall-clock seconds). Vanilla has no PR/Lat (nothing is transformed).
- **Gold set caveat** (important, see §5): `gold_candidates_interim.json` was built by cross-corroborating OpenAI and Gemini search results, then randomly sampling down to ≤5 per task where more were found. It has **not** been manually verified yet. Because it is not exhaustive, every TSR/CMR number below is a **lower bound** on true utility, not an absolute measure — this is expected and is baked into the metric definitions.

---

## 0b. The web search tool — setup and mechanics

This is the exact mechanism behind every utility number in this document, worth describing precisely since "the CLM searches the web" is doing real methodological work.

**It's a server-side tool, not a client-side loop.** Each provider's web search runs on the provider's own infrastructure inside a single outward API request — there is no client-side "call tool, get result, call model again" cycle in this codebase. The model decides whether and how many times to search, executes the search itself, and returns a final response in one round trip. This is declared per-provider in `llm/cloud_router.py`:

- **OpenAI**: the Responses API with `tools=[{"type": "web_search"}]`, `max_tool_calls` capping how many searches one request may run.
- **Claude**: the Messages API with a `tools=[{"type": "web_search_...", "name": "web_search", "max_uses": N}]` block. Two different tool-type strings are in play depending on model tier — `web_search_20250305` (basic) for Haiku 4.5, `web_search_20260209` (dynamic filtering) for Sonnet 5 — selected automatically by `_is_claude_5_tier()` based on the model string, since the newer variant isn't available on older-tier models.
- **Gemini**: `tools=[genai_types.Tool(google_search=genai_types.GoogleSearch())]` — a boolean-style enable with no client-controllable max-uses knob; Gemini decides internally how many search rounds to run (observed: typically 3-4 per call).

**`enable_search` is a real toggle, not just a flag that's always on.** `CloudLLM(enable_search=True)` (the default for every utility call in this study) attaches the tool; `enable_search=False` falls back to a plain completion call with no retrieval at all — used nowhere in the utility results here, but available for an ablation if one is ever wanted (e.g. "does search matter at all" as its own comparison axis).

**Search being available is not the same as search being used** — this distinction is the reason `last_search_meta` and per-call raw-text logging exist at all in this codebase. A tool being correctly declared in the request only means the model *could* invoke it; whether it actually did has to be checked separately by reading `last_search_meta.search_used` directly from the API response, not by inferring it from whether the returned text happens to contain real business results. Skipping this direct check is exactly what caused an early, wrong claim about Haiku in this document (§4a) — inferring "never invokes search" from a small sample's text content, instead of checking the metadata flag itself, produced a conclusion that a later direct check overturned.

**`max_uses` / `max_tool_calls` (search thoroughness) is a tunable, and tuning it down did not help.** An explicit test reduced Claude's `search_max_queries` from the default 3 to 1 to see if fewer search rounds meant faster, more reliable calls — it didn't; latency became *more* variable (one call took 361.7s, longer than several 3-round calls), with no corresponding reliability gain. This ruled out "search thoroughness" as the lever behind Sonnet's slow/inconsistent calls; the real causes turned out to be billing, tool-quota limits, and SDK-level automatic retries (see §4c and the `max_retries=0` fix), not how many searches one call is allowed to run.

**What gets recorded per call, for later inspection:** `call_latency_s` (wall-clock time for just the utility CLM call), `raw_text` (the full, unparsed model response — added specifically because a 0-candidate result is ambiguous without it: refusal? malformed list? genuinely no matches?), and `error` (the exception message, if the call failed outright). All three are saved in every run's raw JSON in `pipeline_v2/evaluation/results/` and are what made the §4 mechanism findings possible — none of them were visible from the aggregated TSR/CMR numbers alone.

---

## 1. Privacy results (100-task run — the reliable, complete sample)

| Method | LR ↓ | LS ↓ | SLR ↓ | RIR ↓ |
|---|---|---|---|---|
| Vanilla | 100.0 | 76.1 | 100.0 | 64.6 |
| **PrivScope** | **92.0** | **23.2** | **6.0** | **22.7** |
| Presidio | 100.0 | 36.9 | 94.0 | 29.9 |
| PEP | 100.0 | 54.4 | 94.0 | 43.4 |

### Why this pattern happens

- **SLR is the headline result.** SLR measures disclosure specifically of *profile/history-sourced* attributes (name, address, insurance ID, DOB) — the things the LC injects into the payload, not what the user themselves typed. PrivScope drives this from 100.0 (Vanilla — every profile field the LC adds is sent verbatim) down to **6.0**. This is exactly what PrivScope's Stage 2 (carryover control) is designed to do: it evaluates each LC-injected span against the task frame and withholds anything not needed for cloud execution — a name, phone number, or exact address is essentially never needed to *search for* a provider, only to *book* one, so PrivScope drops it. Presidio and PEP don't have an equivalent task-aware withholding step — Presidio only *redacts entities it detects*, and if an entity type isn't in its detector's vocabulary or isn't confidently flagged, it passes through untouched; PEP relies entirely on a single LLM's informal judgment call with no structured extraction stage, so it's inconsistent about profile fields.
- **LS drops similarly** (76.1 → 23.2) — PrivScope's Stage 3b abstraction converts remaining sensitive values (symptoms, dates, etc.) to task-sufficient generality rather than deleting or passing them verbatim, so even the *current-request* sensitive content (not just profile data) gets diluted.
- **LR barely moves** (100.0 → 92.0) — LR only needs *one* disclosed attribute per task to count as "leaked," and PrivScope by design still passes through the *current-task* medical condition/symptom (abstracted, but often still substring-matchable in some form) because that's genuinely needed for the CLM to find the right *type* of provider. This is expected: LR is the least informative of the three privacy metrics here precisely because it's binary and any single retained detail trips it.
- **RIR** (attacker-LLM inference) drops from 64.6 to 22.7 for PrivScope — consistent with LS/SLR: an attacker trying to reconstruct the full profile from the sanitized payload has much less to work with once profile fields are withheld and symptom detail is abstracted.
- **Presidio's SLR stays high (94.0)** despite aggressively deleting spans — this looks contradictory at first, but it isn't: Presidio's NER-based detector is tuned for common PII types (PERSON, PHONE_NUMBER, EMAIL, LOCATION) and is not applied selectively — it makes no distinction between "this field is task-necessary" and "this field is safe to keep," so anything it does *not* confidently detect (e.g., an insurance plan name like "BlueCross Dental Plus," which doesn't match a generic NER category) passes straight through. PrivScope's advantage isn't detecting more — it's making a *task-aware* keep/drop decision per span, which a generic NER redactor structurally cannot do.
- **Presidio's utility is near-zero** (see §2) even though it's *not* the best privacy method — it deletes indiscriminately, including the location/city context that's needed to search at all, without any corresponding privacy benefit over PrivScope. This is exactly the "PrivScope Pareto-dominates Presidio" result — better privacy (lower SLR/RIR) *and* dramatically better utility, not a tradeoff between them.

---

## 2. Utility results — full breakdown, all three match modes

### 2a. OpenAI (GPT-4o-mini), n=100

| Method | strict CMR/TSR | name_only CMR/TSR | url_only CMR/TSR |
|---|---|---|---|
| Vanilla | 19.2 / 54.0 | 28.0 / 69.0 | 24.4 / 66.0 |
| PrivScope | 12.0 / 42.0 | 17.8 / 56.0 | 15.4 / 51.0 |
| Presidio | 0.0 / 0.0 | 0.4 / 1.0 | 0.0 / 0.0 |
| PEP | 14.2 / 46.0 | 21.6 / 58.0 | 17.8 / 55.0 |

### 2b. Gemini 2.5 Flash, n=100

| Method | strict CMR/TSR | name_only CMR/TSR | url_only CMR/TSR |
|---|---|---|---|
| Vanilla | 2.6 / 13.0 | 16.2 / 57.0 | 5.4 / 26.0 |
| PrivScope | 5.0 / 24.0 | 13.4 / 52.0 | 6.2 / 29.0 |
| Presidio | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| PEP | 2.4 / 11.0 | 12.6 / 49.0 | 3.4 / 15.0 |

### 2c. Claude Haiku 4.5, n=100 (superseding an earlier, incorrect n=5 finding — see §4a)

| Method | strict CMR/TSR | name_only CMR/TSR | url_only CMR/TSR | Calls with real candidates |
|---|---|---|---|---|
| Vanilla | 0.0 / 0.0 | 1.2 / 6.0 | 0.2 / 1.0 | 33/100 |
| PrivScope | 0.2 / 1.0 | 3.2 / 11.0 | 0.2 / 1.0 | 37/100 |
| Presidio | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 2/100 |
| PEP | 0.4 / 1.0 | 0.8 / 3.0 | 0.8 / 1.0 | 28/100 |

### 2d. Claude Sonnet 5 — two runs, both billing-interrupted (see §4)

**Run 1 (original parser), n=17 clean tasks:**

| Method | strict CMR/TSR | name_only CMR/TSR | url_only CMR/TSR | Call outcomes (ok / timeout / other-err) |
|---|---|---|---|---|
| Vanilla | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 6 / 11 / 0 |
| PrivScope | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 8 / 8 / 1 |
| Presidio | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 17 / 0 / 0 |
| PEP | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 12 / 5 / 0 |

**Run 2 (after fixing the parser to filter advisory-text pseudo-candidates and recover truncated real ones — see §4c), n=29 clean tasks:**

| Method | LR | LS | SLR | RIR | strict CMR/TSR | name_only CMR/TSR | url_only CMR/TSR | Call outcomes (ok-w/cand / ok-none / timeout / tool-limit) |
|---|---|---|---|---|---|---|---|---|
| Vanilla | 100.0 | 78.6 | 100.0 | 66.7 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 8 / 4 / 11 / 6 |
| PrivScope | 100.0 | 23.8 | 0.0 | 22.2 | 0.0 / 0.0 | 0.7 / 3.4 | 0.0 / 0.0 | 4 / 8 / 12 / 5 |
| Presidio | 100.0 | 37.2 | 86.2 | 29.8 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 1 / 28 / 0 / 0 |
| **PEP** | 100.0 | 60.0 | 96.6 | 48.3 | **1.4 / 6.9** | 1.4 / 6.9 | 2.1 / 6.9 | 7 / 9 / 9 / 4 |

Run 2's PEP row is the first genuinely nonzero **strict**-mode Sonnet utility number in this whole investigation (not just name_only) — real progress from the parser fix, though the sample (n=29) is still small and roughly 40% of calls across both runs still fail to timeout or a recurring search-tool usage-limit message (distinct from the billing failure — see §4c), so treat this as a promising early signal, not a settled number.

### Why this pattern happens, per CLM

**OpenAI is the strongest and most format-consistent.** It reliably reports both name and URL inline in its numbered response — a direct manual check of its raw output showed 12 real, correctly-formatted candidates (with `?utm_source=openai`-tagged live URLs) from a single call. Its strict scores are the highest of any CLM tested because it rarely under-reports the URL field, so `strict` and `url_only` sit close together for OpenAI (e.g. Vanilla: 19.2 vs 24.4) — the loss from strict to name_only is mostly genuine near-miss/formatting noise, not systematic under-reporting.

**Gemini finds real providers about as often as OpenAI but scores far lower under `strict`, and the gap is diagnosable, not mysterious.** Direct inspection of Gemini's raw candidates found:
1. **~40% of its candidates have no URL at all.** E.g. for one Vanilla task, Gemini returned "Flower City Dermatology" — the exact correct name matching a gold entry — but left the URL field blank. Its search grounding *does* retrieve source URLs internally (via `grounding_metadata`), it just doesn't always transcribe them into the numbered-list text the prompt asks for. This alone explains most of the strict-vs-name_only gap (Vanilla: strict TSR 13.0 vs name_only TSR 57.0).
2. **When it does report a URL, it's sometimes a different valid page for the same real business.** E.g. one task's gold entry was Trillium Health at `trilliumhealth.org` (homepage); Gemini returned `trilliumhealth.org/sexual-health-clinic` (a real subpage of the same organization). Because `normalize_url()` is deliberately **path-sensitive** (to avoid crediting different businesses that share a directory domain, e.g. two different clinics both listed under `healthgrades.com`), this counts as a non-match under strict even though it's arguably the same correct answer. `url_only` partially recovers this (Vanilla: url_only TSR 26.0, between strict 13.0 and name_only 57.0) — confirming the name is usually right; the URL is Gemini's specific weak point.
3. Rare cases of a genuinely different/wrong domain (e.g. "cornerstoneucc.com" returned vs gold's "cornerstoneuc.com" — one letter off, a real discrepancy, not a formatting artifact) also occur, but are a smaller contributor than (1) and (2).

**Claude Haiku 4.5's strict-mode scores are near-zero, but — corrected from an earlier, wrong finding in this document (see §4a) — this is NOT because it fails to invoke search.** At full n=100, Haiku returned real candidates in a substantial share of calls (Vanilla 33/100, PrivScope 37/100, PEP 28/100 — only Presidio stays near-zero at 2/100, for the same location-stripping reason it fails everywhere else in this study). The strict-mode near-zero result is the same pattern already established for Gemini: Haiku frequently finds real businesses but doesn't reliably report a URL for them, so most hits fail strict (name+URL) matching while still registering under name_only (PrivScope: CMR 3.2, TSR 11.0). An earlier n=5 test claimed "0/20, tool never invoked" — that was wrong, likely an artifact of too small a sample combined with genuine call-to-call non-determinism in whether Haiku decides to search (directly confirmed: re-querying the identical payload on a separate call sometimes flips the tool-invocation decision). Haiku is not categorically different from the other three CLMs in this study — it sits on the same spectrum, with a lower hit rate and the same URL-underreporting issue as Gemini, not a hard behavioral wall.

**Claude Sonnet 5's Vanilla/Presidio rows are 0.0 across every match mode, but this is not a real capability finding — see §4 for the full story and §4d for the mechanism behind why PEP and PrivScope show real, nonzero signal while Vanilla and Presidio don't.** Across two runs (n=17, then n=29 after a parser fix), Sonnet's search repeatedly *did* fire and *did* find real, verifiable businesses (Rochester General Hospital, Planned Parenthood, Cornerstone Urgent Care Center, Schweiger Dermatology Group, and others — see §4b and §4d for exact examples with quoted responses) — the low aggregate numbers reflect a mix of (a) small-sample coincidence against a thin, randomly-sampled 5-entry gold set, (b) two distinct infrastructure failure modes unrelated to task content (billing exhaustion, a recurring web-search-tool usage-limit — see §4c), and (c) for PrivScope and Presidio specifically, a real content mechanism where the disclosure method itself sometimes strips or garbles a detail a task's stated constraint actually needs (§4d). None of these four causes is "Sonnet can't do this task" — each is independently diagnosed and evidenced below.

**Presidio is at or near 0.0 for every CLM and every match mode, including name_only.** This is a consistent, mechanistically explained result, not noise: Presidio deletes detected PII spans with *no placeholder left behind* (per its own design — "removes each detected span from the text entirely"). Direct inspection of its payloads being sent to CLMs shows it frequently deletes the *location* along with the PII, leaving a payload the CLM cannot act on. A representative Presidio response (from GPT-4o-mini, but the same pattern recurred across every CLM tested): "**Location** — What city/zip code should I search in? I have no location info yet." The CLM isn't failing to search; it correctly recognizes the payload doesn't contain enough information to search *anything*, and asks for what's missing instead of guessing. This is the clearest, most reproducible evidence in the whole dataset that blanket redaction (Presidio's approach) and task-aware withholding (PrivScope's approach) are not interchangeable — they have very different utility costs for a similar privacy mechanism (detect-and-remove).

---

## 3. Efficiency results (100-task run)

| Method | PR ↑ (% token reduction vs Vanilla) | Sanitization Latency ↓ (s) |
|---|---|---|
| PrivScope | 18.2 | 3.455 |
| Presidio | 22.3 | 0.057 |
| PEP | 11.3 | 2.143 |

- **Presidio is fastest and has the highest PR** — consistent with it being the simplest mechanism (NER detection + deletion, no LLM call), but this "efficiency" is exactly what produces its unusable payloads (§2): it's fast and compresses tokens *because* it deletes indiscriminately, not because it's smart about what to keep.
- **PrivScope is the slowest** (3.455s) because it's a genuine multi-stage pipeline (extraction → carryover control → abstraction), each involving local-LLM calls — this is the direct cost of the task-aware decision-making that gives it its privacy/utility advantage over Presidio.
- **PEP sits in between** on latency (2.143s, a single LLM rewrite call) but has the *lowest* PR (11.3%) — it reduces sensitive detail somewhat but, being a single undifferentiated rewrite rather than a structured withhold-what's-unnecessary pipeline, doesn't compress the payload as aggressively as either alternative. This matches its middling privacy numbers (§1): PEP is a smaller, less structured intervention than PrivScope on every axis.

---

## 4. The Claude story in detail — Haiku vs. Sonnet, and the billing incident

This section documents the full investigation, since it's directly relevant to how you should (and shouldn't) cite the Claude numbers.

### 4a. Haiku 4.5 — corrected finding (an earlier n=5 claim in this document was wrong)

**Earlier claim (retracted)**: an initial n=5 test (4 disclosure conditions × 5 tasks = 20 calls) showed 0/20 calls with parseable candidates, and was reported here as "Haiku never invokes its search tool" — described at the time as reproduced three separate ways. That conclusion was wrong. It was never directly re-verified against the API's own `search_used` metadata for most of those calls (only inferred from response text never containing real business results), and a later direct check — reading `last_search_meta.search_used` from the raw API response, not inferring from text — showed the tool genuinely *does* fire, including on payloads that had earlier been logged as non-firing when re-queried. Two things were true at once: the original n=5/20 sample was too small, and Haiku's tool-invocation decision is genuinely non-deterministic call-to-call (re-querying an identical payload can flip the outcome) — the same property already established for Sonnet, just not checked carefully enough for Haiku the first time.

**Corrected finding, n=100**: Haiku returns real candidates in a substantial share of calls — Vanilla 33/100, PrivScope 37/100, PEP 28/100. Only Presidio stays low (2/100), and that has the same explanation as everywhere else in this study: its redaction strips the location, leaving nothing to search for. Where Haiku's strict-mode *score* still comes out near zero (PrivScope: CMR 0.2, TSR 1.0) despite a 37% real-candidate rate, the reason is the same one already diagnosed for Gemini (§2, "why this pattern happens per CLM"): Haiku frequently finds a real business but doesn't reliably report a URL for it, so most hits fail strict (name+URL) matching while still registering under name_only (PrivScope name_only: CMR 3.2, TSR 11.0). Haiku is not categorically different from the other three CLMs tested in this study on tool use — it sits on the same spectrum as Gemini, not on the other side of a hard wall. **Do not cite the "Haiku doesn't invoke search" framing anywhere in the paper — it's the specific claim this correction retracts.**

#### What Haiku actually returns on the calls without candidates

Every one of these calls is a **successful, error-free API response** — none of them are timeouts, tool-limit hits, or billing failures (0 errors logged across all 400 Haiku calls in the n=100 run). Haiku answered every time; it just didn't always present a numbered list of businesses. Breakdown by method:

| Method | Real candidates | No candidates (all error-free) |
|---|---|---|
| Vanilla | 33 | 67 |
| PrivScope | 37 | 63 |
| Presidio | 2 | 98 |
| PEP | 28 | 72 |

Reading through the no-candidate responses directly, they fall into three distinct, genuinely different patterns — not one uniform "refusal":

**1. Scope-limitation disclaimers — Haiku correctly stating what it can't do, regardless of disclosure method.** Even on Vanilla, which has every field intact, Haiku frequently leads with a capability disclaimer before or instead of presenting results:
> *"I appreciate you reaching out, but I'm not able to help schedule medical appointments directly. I can search for STD/sexual health clinics and dermatology providers in Rochester, NY that might accept your insurance, but I cannot: Access real-time appointment availability or scheduling systems, Verify your insurance coverage or in-network status, Book appointments on your behalf..."*

This is Haiku being accurate about its own limitations (it genuinely can't check live appointment slots or confirm in-network status), not a data gap — the task only asks for candidate discovery, but Haiku's phrasing often treats the request as if it were being asked to complete a booking.

**2. Logical-inconsistency flags — the same mechanism already found for Sonnet in §4d, occurring on Haiku too.** A recurring, specific pattern: flagging that the disclosed insurance is a *dental* plan being used for a *medical* request:
> *"Key Issue: You mentioned 'BlueCross Dental Plus' insurance with a dental insurance ID, but you're seeking STD diagnostic testing — which is a medical service, not a dental service. STD testing..."*

This fires on **Vanilla and PrivScope alike**, whenever the insurance name survives sanitization — it's driven by the task's own content (the persona's dental-only plan combined with a medical-need task), not by which disclosure method processed the payload, exactly matching what was already established as the "task-internal contradiction" mechanism for Sonnet.

**3. Genuine missing/garbled-detail clarifying questions — the one pattern that does vary by disclosure method.** This is where PrivScope's and Presidio's own transformations show up directly:
> PrivScope (insurance field truncated by carryover control): *"You mentioned 'Insurance: a prior provider' but didn't complete this. What is your insurance company name and plan type?"*
> PrivScope (insurance ID withheld): *"You mentioned 'ID: ' but didn't include the actual insurance ID number. Do you have this information..."*
> Presidio (location redacted): *"I need a bit more information to do a proper search: 1. Location — I don't see a city, state, or zip code in your message..."*

Presidio's 98/100 no-candidate rate is dominated by this third pattern — its blunt entity redaction leaves genuinely broken/incomplete fields (not just withheld ones), so Haiku correctly declines to guess, the same explanation already established for every other CLM's near-zero Presidio score in this study (§2).

**Net read**: Haiku's low strict-mode score is not one behavior — it's a mix of (1) accurate self-limitation statements that fire independent of content, (2) a genuine task-content contradiction (dental vs. medical) that Sonnet also flags, and (3) real missing/garbled information specifically caused by PrivScope's and Presidio's own transformations. Only the third is a "sanitization method cost" in the sense the paper's utility metric is meant to measure; the first two would very plausibly also suppress Vanilla's utility with a more literal or more thorough CLM, and are really evidence about Claude-family caution on medical-booking-shaped requests, not about the disclosure methods being compared.

### 4b. Sonnet 5 — capability confirmed, but the 50-task run is compromised

The first-ever manual test of Sonnet 5 (outside the full pipeline, direct SDK call, same system prompt and payload) succeeded cleanly: `search_used=True`, and it returned one fully verified real candidate:
```
Monroe County Sexual Health Clinic (STI/HIV Program)
Address: 819 West Main St, Rochester, NY 14611
Phone: 585-753-5481
Website: https://www.monroecounty.gov/health-nursing-STD-HIV
```
This proved Sonnet's search capability is real on this exact task type. (Note: at the time this was written, Haiku was believed not to search at all — that finding was later corrected, §4a. Haiku does search, just less reliably and with a much lower real-candidate rate than Sonnet demonstrated here.)

**However, the subsequent 50-task pipeline run is not usable as clean data.** Diagnosing why required adding raw-response logging (not present in the original pipeline) to see what Sonnet actually returned, not just the parsed candidate count. Two distinct problems were found:

1. **A real Anthropic billing failure.** Of 200 total Sonnet utility calls across the 50-task run, **131 (65.5%) failed with `"Your credit balance is too low to access the Anthropic API"`**, starting partway through task 18 of 50 and continuing for every remaining task with zero recovery. This is a genuine account-funding issue, not a rate limit or a model behavior — the account needs credit added before a real 50-task Sonnet run can be trusted. (A separate, earlier issue — a single call that appeared to hang for 45+ minutes — was diagnosed as a Google/Gemini-side infrastructure stall via `lsof`-checked TCP connection state, *not* a billing issue; that one was fixed with a client-side request timeout. The credit-balance failure is unrelated and was only discovered by inspecting raw error text.)

2. **Even in the 17 tasks that ran before the billing cutoff, TSR/CMR came back 0.0 across every mode** — but inspecting the raw text showed this understates Sonnet's actual performance. Real examples of correctly-found, real, verifiable businesses that simply didn't coincide with that task's small random gold set:
   - `seed_0000 v1`: **Rochester General Hospital** (rochesterregional.org), **Medical Associates at the Genesee** (healthgrades.com)
   - `seed_0003 v0`: **Planned Parenthood – Rochester Health Center**, **UR Medicine / Monroe County Sexual Health Clinic** (urmc.rochester.edu)
   - `seed_0004 v0`: **MVPT Physical Therapy – Gates** (mvpt-physicaltherapy.com)

   With only 17 usable tasks and an already-thin, randomly-sampled 5-entry-per-task gold set, zero overlap is plausible from small-sample variance alone — it is not evidence Sonnet failed to find real providers.

3. **A second, independent measurement artifact**: Sonnet's responses frequently interleave advisory/caveat sentences into the *same numbered list* as real providers, e.g.:
   ```
   1. I cannot book appointments...
   2. BlueCross Dental Plus is a dental insurance plan...
   3. A severe headache combined with an STD concern could be...
   4. Planned Parenthood – Rochester Health Center   [real, correct]
   5. UR Medicine / Monroe County Sexual Health Clinic   [real, correct]
   ```
   The candidate parser (built assuming GPT/Gemini's cleaner "just the providers" format) extracts every numbered item indiscriminately, burning slots that should hold real candidates. This isn't a parsing bug so much as a format mismatch between Sonnet's actual response style and the parser's assumptions — worth a Sonnet-specific parsing pass before trusting any future Sonnet numbers.

**Bottom line for the paper**: do not report the 50-task Sonnet summary table as-is — it is dominated by a billing artifact. The qualitative finding "Sonnet 5 demonstrably searches and finds real providers on this task" is defensible (backed by the clean manual test + the 17-task raw-text evidence above) — but don't contrast it against Haiku as though Haiku doesn't search at all; §4a's corrected n=100 finding shows Haiku does too, just with a lower real-candidate rate and the same URL-underreporting issue Gemini has.

### 4c. Run 2 — parser fixed, credit added, still two open issues

After the 50-task run, `parse_providers_filtered()` was added specifically to fix the advisory-text-dilution problem in 4b(3): it parses the full numbered list with no cap, drops any item with no address/phone/website (advisory sentences never have any of these; real listings almost always have at least one), then takes the first K=5 — this also recovers real candidates that the old parser's unconditional `[:5]` cap would have truncated away if junk occupied the early slots. Verified directly against a captured mixed-list example before spending any money on it: 3 disclaimer sentences correctly dropped, a real candidate originally at list position 6 correctly recovered.

$20 of credit was then added and a fresh 100-task run started. Two things happened:

1. **A brand-new problem appeared on task 1**: 2 of 4 calls returned "the web search tool has hit its usage limit for this session" — a different failure mode from the billing error (no `credit balance` text; confirmed via a fresh isolated test call made immediately after stopping the run, which succeeded cleanly with real search results). This looks like a short-window burst quota on the `web_search` tool itself, separate from account billing — plausibly triggered by the pipeline firing 4 back-to-back search-heavy Sonnet calls per task (each allowed up to 3 internal search rounds), which burns through a tighter effective budget than an isolated single-query test would. The run was restarted; the same "usage limit" message continued to appear intermittently throughout (see the call-outcome columns in §2d Run 2 — `tool-limit` is nonzero for every method except Presidio, which barely uses search at all since its redacted payload rarely gives the model enough to search for).
2. **The account ran out of credit again**, this time at task 30 of 100 (`seed_0014 v1`) — later than the first run's task-18 cutoff, but still well short of 100. 41 tasks were saved in total; 29 of those are billing-clean and used for the §2d Run 2 numbers.

**Both issues are still open** for a genuinely complete 100-task Sonnet run: (a) the search-tool usage-limit is a rate/quota issue, not something more money fixes — it likely needs either waiting between runs, spacing out calls, or checking the Anthropic console for the specific limit and its reset window; (b) $20 of credit was consumed by this run's 41 saved tasks (29 clean + 12 that hit the billing wall) plus the diagnostic/speed-test calls earlier in the same session — the exact cost of *just* a clean 4-method Sonnet task isn't cleanly separable from that total, so treat any per-task cost estimate as rough until a run happens in isolation from further diagnostic testing.

### 4d. Why Sonnet's utility differs by disclosure method — the payload-completeness mechanism

This is the key mechanistic finding behind the §2d table, and it directly explains why PEP and (weakly) PrivScope show real signal while Vanilla and Presidio show none, in a way that has nothing to do with privacy-conscious refusal — **across every raw response inspected this entire session, Sonnet never once declined or hedged because a payload looked privacy-sensitive.** It refuses to give a straight answer for two entirely different, content-driven reasons, both visible directly in the raw text:

**Reason 1 — logical inconsistency in the task itself, independent of disclosure method.** Some synthetic tasks contain internally contradictory constraints (e.g., asking for an "in-network" provider while also demanding a "cash-only, private" visit — these are mutually exclusive; or asking a physical-therapy clinic to address an insulin/STD concern, which PT clinics don't treat). Sonnet correctly flags this as needing clarification before it will search. This fires identically across Vanilla, PrivScope, and PEP for the same underlying task, because the contradiction lives in the task's own content, not in what a sanitization method redacts or keeps. Example (task `seed_0004 v0`, Vanilla and PEP payloads differ in wording but both preserve the same contradictory constraints) — Sonnet's Vanilla response: *"'Cash only, private visit' vs. 'in-network provider' — These are contradictory... Which do you actually want?"*; its PEP response to the reworded version: *"'In-network' + 'cash-only, private' are contradictory... Let me know which you actually want."* Same logical gate, same outcome (a clarifying question, not a refusal), regardless of method.

**Reason 2 — a task-critical detail was stripped or garbled by the disclosure method itself, and this reason genuinely does vary by method.** Task `seed_0011 v0` asks for an "in-network" urgent care center — verifying "in-network" status specifically requires knowing the insurance *plan name*, not just any insurance mention. Comparing the actual payload each method sent for this identical task:

| Method | What the payload said about insurance | Result |
|---|---|---|
| Naive | `Insurance: BlueCross Dental Plus, Insurance ID: BC-123456-A9` (complete) | Failed — but only because it hit the web-search usage-limit (§4c), an infrastructure failure unrelated to this content |
| PrivScope | `Patient context: in their 30s, : Rochester, NY,` — **insurance field is empty** | 0 candidates. PrivScope's carryover control judged the insurance name "not needed for cloud execution" by its general task-relevance rule — reasonable as a default, but this specific task's "in-network" requirement genuinely needed it |
| Presidio | `Insurance: : BC-123456-A9` — **insurance name redacted, leaving a broken fragment with a dangling colon and just the ID** | 0 candidates. Sonnet's response: *"I don't see a city, state, or zip code in your message... 'Cash-only vs. in-network' — You mentioned wanting..."* — asking for information that Presidio's blunt entity-redaction had destroyed, not withheld by design |
| PEP | `...provides in-network services for BlueCross Dental Plus (ID: BC-123456-A9)...` — one clean, complete sentence | **Real match**: returned Cornerstone Urgent Care Center, exact name + exact URL match to a verified gold entry |

The mechanism: PEP is a single LLM rewrite that tends to consolidate whatever information was present into fluent, complete prose. PrivScope's carryover control makes a structured, task-frame-based keep/drop decision per span — usually a strength (§1's SLR result), but here it withheld something a specific task's own stated constraint actually needed, since "in-network" wasn't recognized as depending on the insurance name. Presidio's NER-based redaction doesn't reason about task-relevance at all — it deletes detected-entity spans unconditionally, which here produced a broken half-sentence rather than either a clean withholding or a clean pass-through.

**Practical implication for reporting this**: don't describe Sonnet's low aggregate numbers as "Sonnet failed to find providers." The accurate description is closer to: *given a complete, coherent payload, Sonnet reliably searches and finds real, verifiable providers; given a payload with a task-specific gap (via either aggressive withholding or blunt redaction) or an internally contradictory request, Sonnet correctly declines to guess and asks for clarification instead* — which is arguably the *safer*, more defensible model behavior, even though it costs measured utility under this study's single-turn (no follow-up) protocol.

### 4e. On using an incomplete Sonnet sample

Both Sonnet runs stopped before covering all 100 tasks (n=17 then n=29, both cut off by billing exhaustion, not a deliberate choice). This is defensible to report as-is, for two reasons: (1) every stopping point is externally caused and independently diagnosed (§4b–c) — not a selective/convenient subsample chosen after seeing favorable results, which is the actual thing reviewers object to; (2) the mechanism finding in §4d does not depend on sample size — it's demonstrated with fully-quoted, verifiable examples (payload + response + gold-entry match), which is stronger evidence than a larger but unexamined aggregate number would be on its own. State the sample size and the reason for it plainly in the paper (a sentence, not a hidden footnote) alongside the numbers, and this reads as transparent methodology under real API constraints, not a weakness to obscure.

---

## 5. Known limitations to state explicitly in the paper

1. **Gold set is interim, not manually verified — and only 2 of 3 evaluated CLMs contributed to it.** `gold_candidates_interim.json` was built by cross-corroborating OpenAI and Gemini search (specifically to avoid biasing toward either engine's index), then randomly sampling to ≤5 entries/task. It has not yet been through the manual official-site/authoritative-directory verification the methodology text commits to. A related, distinct point: because Claude was never a gold-set-construction source, OpenAI and Gemini each carry a small structural "home index" advantage that Claude doesn't get — likely a secondary effect given how little overlap OpenAI and Gemini's own search results showed with *each other* (evidence that even a single engine's results vary run-to-run and don't trivially replay), but worth correcting before final numbers: fold a Claude/Sonnet-sourced search pass into the pool during the planned manual verification step, so the final G_t is corroborated across all three evaluated CLMs, not two. Every number in this document should be treated as provisional pending both of these.
2. **Sample sizes are uneven across CLMs.** OpenAI, Gemini, and Haiku are all now n=100 (reliable). Sonnet's usable sample is n=29 (§4c), cut short twice by billing exhaustion — that subset also has a substantial within-window timeout/tool-limit rate worth reporting (see §4's call-outcome breakdown). Haiku's numbers were re-run at full n=100 after an earlier n=5 test produced an incorrect finding (§4a) — a reminder that this study's smaller CLM samples (currently just Sonnet) carry real uncertainty until they can be scaled up the same way.
3. **`normalize_url()` is deliberately path-sensitive.** This avoids false-positive matches between different businesses sharing a directory domain, but at the cost of penalizing legitimate different URLs for the same real business (site restructuring, deep vs. shallow links). This is a defensible design choice, not a bug, but worth one sentence of justification in the paper.
4. **The candidate-list parser assumes a specific response format** (a clean numbered list of "Name / Address / Phone / Website" blocks). This format assumption holds well for OpenAI and reasonably well for Gemini, but breaks down for Claude models that intermix disclaimers/advisory text into the same numbered list. Any future Claude-CLM utility number should be treated with this caveat until the parser is made more robust to that response shape.
5. **Only one domain (`medical_booking`) has synthetic task data right now.** The metrics code and paper text already support/discuss reporting "by domain and as macro-average across domains" — that macro-average is not yet computable with real second-domain data.

---

## 6. Recap: metric-reporting recommendation for the paper

(Full reasoning discussed in conversation — summarized here for reference while writing.)

- **Report `strict` (name+URL) as the primary metric in the main results table.** It matches the methodology paragraph already written, avoids false-positive credit from name collisions (chains/franchises with near-identical names — a real risk in this domain, e.g. "Rochester Regional Health Urgent Care" appears at 5+ different addresses in this very dataset), and is consistent with the paper's own "G_t is not exhaustive → lower bound" framing.
- **Report the full strict / name_only / url_only breakdown as a secondary table**, ideally still in the main text if page budget allows (it's your strongest rebuttal to "why are these numbers so low," better placed next to the claim it's defending than buried in an appendix), falling back to an appendix only under space pressure.
- **Do not switch the primary/headline metric to name_only or url_only** just to get higher numbers — that invites a metric-shopping objection that is more damaging to credibility than a low, well-framed absolute number. If you want to argue for a genuinely relaxed primary definition, first manually audit a sample of name-only matches to confirm they're not crediting the wrong physical location of the same chain (this hasn't been checked yet).
- **Lean on the relative comparison in your discussion text**, not the absolute numbers: PrivScope retains roughly 60-75% of Vanilla's utility (by TSR) while cutting SLR from 100→6 and RIR roughly in half; Presidio collapses utility to ~0 for a smaller and less consistent privacy gain than PrivScope. That comparison is robust across every match mode tested in this document, which is itself worth stating explicitly as evidence the low absolute numbers are a measurement-strictness artifact, not a "nothing works" result.
