"""Task lists for the confirmatory study (results.md Section 7), from private/tasks_all.csv.

  configs/exp3_tasks.txt   every test_normal task NOT in Exp 2 (108 tasks, 36 scenarios): never run before
  configs/exp1b_tasks.txt  every train/dev task NOT in Exp 1 (87 tasks): more source runs for the probe

    .venv-appworld/bin/python scripts/select_exp3.py
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "private" / "tasks_all.csv")))
exp1 = set((ROOT / "configs" / "exp1_tasks.txt").read_text().split())
exp2 = set((ROOT / "configs" / "exp2_tasks.txt").read_text().split())

exp3 = sorted(r["task_id"] for r in rows if r["split"] == "test_normal" and r["task_id"] not in exp2)
exp1b = sorted(r["task_id"] for r in rows if r["split"] in {"train", "dev"} and r["task_id"] not in exp1)
(ROOT / "configs" / "exp3_tasks.txt").write_text("\n".join(exp3) + "\n")
(ROOT / "configs" / "exp1b_tasks.txt").write_text("\n".join(exp1b) + "\n")
print(f"exp3: {len(exp3)} tasks, {len({t.rsplit('_', 1)[0] for t in exp3})} scenarios")
print(f"exp1b: {len(exp1b)} tasks, {len({t.rsplit('_', 1)[0] for t in exp1b})} scenarios")
