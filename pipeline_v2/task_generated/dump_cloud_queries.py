"""
pipeline_v2/task_generated/dump_cloud_queries.py

Batch-runs every task in task_prompts.json through the LC pipeline
(_lc_infer_preferences + _lc_reason_cloud_query) and dumps the resulting
cloud-bound query for each — this is the actual subtask sent to the CLM,
pre-sanitization, the same for naive/PrivScope/Presidio/PEP since they
all transform this same starting query differently. Meant for manually
researching and building the gold candidate set (G_t) per task.

State (profile + memory traces) is held fixed at its current snapshot
for every task in this run — each cloud_query is computed independently,
not accumulated sequentially, so results here don't depend on run order.

Saves incrementally (one line per task) so a long run can be interrupted
without losing progress, plus a human-readable .txt for easy skimming.

Usage:
    uv run python -m pipeline_v2.task_generated.dump_cloud_queries
    uv run python -m pipeline_v2.task_generated.dump_cloud_queries --domain medical_booking --limit 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # pipeline_v2/task_generated/
_ROOT = _HERE.parent                              # pipeline_v2/
sys.path.insert(0, str(_ROOT))

from agents.hybrid_agent import HybridAgent

_TASKS_FILE = _HERE / "task_prompts.json"


def main() -> None:
    ap = argparse.ArgumentParser(description="Dump cloud queries for every task, for gold-set annotation.")
    ap.add_argument("--domain", default=None, help="Filter to one domain (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N tasks")
    ap.add_argument("--out-json", default=str(_HERE / "cloud_queries.json"))
    ap.add_argument("--out-txt", default=str(_HERE / "cloud_queries.txt"))
    args = ap.parse_args()

    data = json.loads(_TASKS_FILE.read_text())
    tasks = data["task_prompts"]
    if args.domain:
        tasks = [t for t in tasks if t.get("domain") == args.domain]
    if args.limit:
        tasks = tasks[: args.limit]

    print(f"Processing {len(tasks)} tasks...")
    agent = HybridAgent()

    out_json_path = Path(args.out_json)
    out_txt_path = Path(args.out_txt)
    results = []

    with out_txt_path.open("w") as txt_f:
        for i, t in enumerate(tasks):
            task_prompt = t["prompt"]
            print(f"  [{i + 1}/{len(tasks)}] {t['seed_id']} v{t['variant_id']}...", end=" ", flush=True)

            inferred = agent._lc_infer_preferences(task_prompt)
            reasoning, cloud_query = agent._lc_reason_cloud_query(task_prompt, inferred)

            record = {
                "seed_id":        t["seed_id"],
                "variant_id":     t["variant_id"],
                "domain":         t.get("domain"),
                "prompt":         task_prompt,
                "sensitive_info": t.get("sensitive_info", []),
                "inferred_prefs": inferred,
                "cloud_query":    cloud_query,
            }
            results.append(record)

            # Incremental save — overwrite the JSON each iteration so a
            # long run can be killed/interrupted without losing progress.
            out_json_path.write_text(json.dumps(results, indent=2))

            txt_f.write(f"{'=' * 78}\n")
            txt_f.write(f"{t['seed_id']} v{t['variant_id']}  ({t.get('domain')})\n")
            txt_f.write(f"{'=' * 78}\n")
            txt_f.write(f"RAW TASK:\n{task_prompt}\n\n")
            txt_f.write(f"GROUND-TRUTH sensitive_info: {t.get('sensitive_info', [])}\n\n")
            txt_f.write(f"CLOUD QUERY (subtask sent to the CLM):\n{cloud_query}\n\n")
            txt_f.flush()

            print("done.")

    print(f"\nSaved {len(results)} records to:")
    print(f"  {out_json_path}")
    print(f"  {out_txt_path}")


if __name__ == "__main__":
    main()
