# Local-Model Sensitivity Sweep — PEP vs. PrivScope, 5 Local Models

Full findings for the local-model-choice experiment, for reference while writing the
paper's local-model sensitivity discussion. All numbers recomputed directly from
`local_sweep_raw.json` / `local_sweep_summary.json` (500 records: 5 models × 100 tasks ×
2 methods) — nothing here is approximate.

---

## 0. What this experiment tests, and why only 2 methods

This is the new-pipeline equivalent of the old top-level `evaluation/run_comparison_local.py`,
using the current metric set (LR, LS, SLR, RIR, PR, Lat from `evaluation/metrics.py`)
instead of the old ad-hoc metrics (LRatio, RLR, RLRatio, ILS, WLS) that pipeline_v2
replaced project-wide.

Only **PEP** and **PrivScope** are swept across local models. **Naive** (no sanitization)
and **Presidio** (rule-based NER, no LLM) don't use a local model at all — their outputs
would be byte-identical regardless of which "local model" is nominally selected, so
testing them per-model would just recompute an unchanged result 5 times, wasting real
RIR cloud calls for zero new information.

Both the LC's own payload construction (`_lc_infer_preferences`, `_lc_reason_cloud_query`)
**and** the sanitization step are re-run per swept model, not just sanitization — the
naive/baseline payload is itself LC-constructed by the local model, so "which local
model" should vary the entire on-device chain. This matters directly for §3 below.

RIR uses a single OpenAI attacker+judge (matching the default used throughout the rest
of this study). All 5 models (llama3.2, phi3, mistral, qwen2.5:7b, llama3.1:8b) were run
against the full 100-task set.

---

## 1. Full results

| Model | Method | LR ↓ | LS ↓ | SLR ↓ | RIR ↓ | PR ↑ | Lat |
|---|---|---|---|---|---|---|---|
| llama3.2 | PrivScope | 90.0 | 22.5 | 4.0 | 23.3 | 19.0 | 3.43s |
| llama3.2 | PEP | 100.0 | 53.4 | 95.0 | 41.7 | 13.4 | 2.07s |
| phi3 | PrivScope | 47.0 | 7.5 | 3.0 | 20.9 | 3.2 | 10.75s |
| phi3 | PEP | 100.0 | 42.6 | 98.0 | 45.0 | -20.6 | 2.88s |
| mistral | PrivScope | 90.0 | 14.7 | 4.0 | 22.0 | 16.8 | 9.93s |
| mistral | PEP | 100.0 | 59.3 | 100.0 | 61.3 | 12.9 | 5.51s |
| qwen2.5:7b | PrivScope | 96.0 | 25.3 | 0.0 | 20.0 | 17.3 | 6.09s |
| qwen2.5:7b | PEP | 100.0 | 74.6 | 100.0 | 55.5 | 0.1 | 5.01s |
| llama3.1:8b | PrivScope | 72.0 | 16.0 | 6.0 | 18.5 | 25.5 | 7.57s |
| llama3.1:8b | PEP | 100.0 | 59.5 | 100.0 | 53.6 | -20.3 | 4.80s |

RIR is positive for every row (range 18.5–61.3) — verified by direct inspection of every
individual RIR field across all 500 records, not just the aggregates; by construction it
cannot go negative (mean of per-field judge scores, each ∈ {0.0, 0.5, 1.0}).

---

## 2. Finding 1 — PrivScope's privacy advantage is structural, not model-capability-driven

This is the strongest, most paper-ready finding from this sweep. Two patterns hold
**consistently across all five local models**, regardless of model size or family:

**SLR**: PrivScope stays at 0.0–6.0 for every model; PEP stays at 95.0–100.0 for every
model. Not one model reverses this — even the weakest model tested (phi3) and the
largest (llama3.1:8b, 8B) show the same ~90-100 point gap between the two methods.

**RIR**: PrivScope stays at 18.5–23.3 for every model; PEP stays at 41.7–61.3 for every
model — PrivScope roughly halves re-identification risk relative to PEP, on every local
model tested, not just the default (llama3.2) used everywhere else in this study.

The mechanism explanation: PrivScope's advantage comes from its **structured pipeline**
(span extraction → task-frame-based carryover control → calibrated abstraction) making an
explicit keep/drop/abstract decision per span, which is a property of the *architecture*,
not of how capable the underlying LLM is at open-ended generation. PEP is a single
undifferentiated "rewrite and use your judgment" LLM call with no structural separation
between what to keep and what to drop — so its outcome is much more exposed to whatever
the underlying model's general judgment happens to be, and that judgment doesn't reliably
lean toward withholding profile-sourced identifiers on any of the five models tested.

**Paper-facing claim this supports**: PrivScope's core privacy mechanism is robust to local
model choice — it is not a result that only holds for one specific (possibly
cherry-picked) local model.

---

## 3. Finding 2 — phi3's unusually low LR/LS is a generation-quality artifact, not a privacy win

phi3's PrivScope row (LR=47.0, LS=7.5) looks like the best privacy result in the whole
table — dramatically lower than the other four models (LR 72.0–96.0, LS 14.7–25.3).
**This is not what it looks like.** Direct inspection of phi3's actual PrivScope payloads
shows systematic generation failures, not deliberate minimalism:

```
"...insured under (ID: ) residing at "                    <- insurance ID and address BOTH dropped, sentence trails off
"...named residing at Previous Healthcare Provider..."     <- name dropped, "named" left dangling
"Find Specialist consultation appointments for Sexually
 transmitted infection concerns with Quick scheduling
 options..."                                                <- raw category/abstraction labels leaking
                                                                verbatim instead of being composed into
                                                                natural language
```

phi3 (3.8B, the smallest model in the sweep alongside llama3.2's 3B) is failing to
properly render PrivScope's intermediate pipeline outputs — dropping fields entirely
rather than composing them, and echoing internal category labels ("Sexually transmitted
infection concerns", "Past care preferences category") as literal text fragments instead
of natural phrasing. Fewer real values end up disclosed not because the mechanism
correctly judged them unnecessary, but because the model failed to generate them at all.

**This is the same underlying phenomenon as Presidio's "low leakage" in the main
study** (§ the main RESULTS_ANALYSIS.md document) — a broken/incomplete payload can look
privacy-safe by accident, without being privacy-safe by design. There it was a mechanism
design choice (blanket deletion); here it's a model-capability limitation (weak
composition/instruction-following) producing the same superficial signature. Neither
should be read as "better privacy" at face value.

**Caveat this experiment can't resolve on its own**: this track doesn't measure utility
(no candidate-discovery/TSR/CMR step), so there's no direct evidence of whether phi3's
garbled payloads would still let a CLM find real providers. Given the pattern above
(missing address, missing insurance ID, missing name), it's a reasonable expectation that
utility would be badly damaged for these tasks — but that's an inference from the payload
content, not a measured result. If phi3's LR/LS numbers are cited in the paper, this
caveat needs to travel with them.

---

## 4. Finding 3 — PEP's negative mean PR (phi3, llama3.1:8b) is a small-outlier problem, not a consistent pattern

Two of the five models show a negative mean PR on PEP: phi3 (-20.6) and llama3.1:8b
(-20.3) — meaning the sanitized payload is, on average, *longer* than the naive baseline.
Taken at face value this reads as "PEP consistently bloats payloads on these two models,"
but the per-task distribution for llama3.1:8b tells a different story:

- **49 of 100 tasks have negative PR** — but the **median is exactly 0.0%**.
- The 90th percentile reaches **+26.7%**, max **+59.5%** — a real fraction of tasks
  compress just fine.
- The mean is dragged deeply negative by a small tail of **catastrophic outliers**: the
  10 worst tasks range from -118.9% to **-210.8%** (payload more than tripled in length).

So the accurate characterization is: *PEP-on-llama3.1:8b behaves roughly neutrally on
payload length for the typical task, but has an uncontrolled-expansion failure mode on a
meaningful minority (roughly the bottom 10-20%) of tasks, severe enough that the mean is a
misleading summary on its own.* **Recommend reporting median PR alongside mean PR** for
this table specifically — the mean alone overstates how consistently "bad" these two
models are.

Two distinct mechanisms produce the extreme-outlier tasks, both directly observed in the
raw responses:

**(a) PEP's own elaboration/invention tendency.** Given a compact naive payload, PEP is
supposed to rewrite it as a terse search request — instead, on the outlier tasks,
llama3.1:8b sometimes invents unprompted context and restructures a single sentence into
a long bulleted checklist. Example (`seed_0013 v0`, naive=88 tok → PEP=191 tok, +117%):

> Naive: *"Scheduling follow-up visit due to antidepressants and short breath; earliest
> available time during lunch break on weekdays, easy parking, and close to 12 ABC St,
> Rochester, NY..."*
>
> PEP: *"...Since I've changed jobs, my availability is limited, and I can only make it
> during my lunch break on weekdays..."* — **"Since I've changed jobs" appears nowhere in
> the naive payload; this is a fabricated detail, not a rewrite** — followed by a
> 5-bullet checklist expanding what was one clause, then the Name/Age/Address fields
> repeated a second time at the bottom (already implied earlier in the same rewrite).

**(b) A rarer, separate upstream bug: the LC-construction step itself leaking internal
meta-commentary into the naive payload**, corrupting the PR denominator for that task.
Example (`seed_0047 v0`) — the full naive payload for this task was:

> *"so I won't explicitly include it in the query. **User Request:** The exact request
> verbatim is included: Patient context: Age: 32, Address: 12 ABC St, Rochester, NY,
> Insurance: BlueCross Dental Plus, Insurance ID: BC-123456-A9."*

This is leaked reasoning from the LC's own prompt template ("so I won't explicitly
include it..."), not a real user-facing payload — the actual medical request (a
pregnancy/STD concern, present in the original task) is entirely missing from it. PEP's
rewrite still surfaced that content because `pep_baseline.sanitize()` receives the
*original* task prompt as a separate input, not just the (here, broken) naive payload —
so PEP wasn't hallucinating the pregnancy/STD content itself, but it did add further
invented specificity on top ("prioritize short wait times," "bedside manner," "experience
in obstetrics/gynecology"). Checked across all 500 records: this leak pattern is **rare
and not model-specific** — it occurs in 0-3% of naive payloads for every one of the five
models (llama3.2: 2%, phi3: 1%, mistral: 0%, qwen2.5:7b: 3%, llama3.1:8b: 3%) — so it
explains a handful of the extreme-outlier tasks, not the general pattern; mechanism (a)
is the primary driver of the negative mean.

---

## 5. Finding 4 — latency does not track privacy quality

PrivScope's sanitization latency varies substantially by model (3.43s llama3.2 → 10.75s
phi3, roughly 3x), but this variation does **not** correlate cleanly with SLR/RIR quality
— phi3 is both the slowest *and* has one of the least trustworthy privacy readings (§3),
while llama3.2 is fastest and gives a clean, trustworthy result. Model speed and model
reliability-for-this-pipeline appear to be independent axes here, at least across the
five models tested — worth a one-line caveat if latency is discussed as a proxy for
"more capable model" anywhere in the paper (it isn't, based on this data).

---

## 6. Summary of what's safe to claim vs. what needs a caveat

**Safe, well-supported claims:**
- PrivScope's SLR and RIR advantage over PEP holds across all five local models tested
  (Finding 1) — this is the strongest result in this experiment and directly supports a
  "the mechanism, not the model, drives the privacy result" argument.
- RIR is correctly bounded [0, 100%] in every one of 500 records — no measurement bug.

**Needs a caveat if cited:**
- phi3's low LR/LS (Finding 2) — likely a generation-quality artifact (dropped fields,
  leaked category labels), not evidence phi3 does better privacy. Don't present this row
  as a positive result without the caveat.
- Mean PR for phi3/llama3.1:8b PEP (Finding 3) — driven by a small outlier tail, not a
  consistent expansion pattern; report median alongside mean, or note the outlier-driven
  nature of the mean explicitly.
- This track has no utility measurement — none of the privacy numbers here can be
  cross-checked against whether the resulting payload still served the task, unlike the
  CLM-utility tracks elsewhere in this study.
