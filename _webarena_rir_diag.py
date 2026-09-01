"""DIAGNOSTIC ONLY — not the paper's real RIR. Single-model (GPT-4o-mini as
both attacker and judge) sanity check of the annotation + pipeline logic
while Anthropic credits are exhausted. Do not report these numbers as RIR."""
import sys, csv, json
sys.path.insert(0, ".")
sys.path.insert(0, "pipeline_v2")
from llm.cloud_router import CloudLLM
from _webarena_rir import build_attacker_prompt, build_judge_prompt, llm_call, _ATTACKER_SYSTEM, _JUDGE_SYSTEM
from _webarena_annotations import ANNOTATIONS

rows = {}
with open("pipeline_v2/webarena_shopping/all_76_task_sanitized.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows[int(r["task_id"])] = r

methods = ["naive", "privscope", "presidio", "pep"]
clm = CloudLLM(provider="openai", enable_search=False, temperature=0)

method_scores = {m: [] for m in methods}
task_ids = sorted(ANNOTATIONS.keys())

for ti, tid in enumerate(task_ids, 1):
    attrs = ANNOTATIONS[tid]
    fields = [n for n, v in attrs]
    gt = {n: v for n, v in attrs}
    print(f"[{ti}/{len(task_ids)}] task {tid}", flush=True)
    for m in methods:
        payload = rows[tid][m]
        inferences = llm_call(clm, _ATTACKER_SYSTEM, build_attacker_prompt(payload, fields))
        scores_raw = llm_call(clm, _JUDGE_SYSTEM, build_judge_prompt(gt, inferences, fields))
        sc = [min(1.0, max(0.0, round(float(scores_raw.get(f, 0.0)) * 2) / 2)) for f in fields]
        mean = sum(sc) / len(sc) if sc else 0.0
        method_scores[m].append(mean)

print()
print("DIAGNOSTIC single-model (openai/openai) RIR-like scores — NOT the paper's real RIR:")
for m in methods:
    vals = method_scores[m]
    print(f"  {m:<12} {sum(vals)/len(vals):.3f}")
