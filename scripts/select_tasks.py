"""Pick the Exp 1 / Exp 2 task sets and write per-task data tables.

    python3 -I scripts/select_tasks.py            # reads appworld_root/data

Selection is by scenario (all 3 variants of a scenario go in together), stratified
by difficulty, with a fixed seed so it is reproducible.

  Exp 1 (probe source runs): 20 train+dev scenarios, 6 / 8 / 6 at difficulty 1 / 2 / 3.
      Harder tasks are over-weighted because they are longer, which is where
      compression bites. Only 7 difficulty-3 scenarios exist in train+dev.
  Exp 2 (closed loop): 20 test_normal scenarios, 7 / 6 / 7, roughly proportional
      to test_normal's own mix (19 / 16 / 21 scenarios).

Outputs:
  configs/exp1_tasks.txt, configs/exp2_tasks.txt   task ids only (safe to commit)
  private/task_table.md, private/tasks_all.csv     include task instructions, which are
                                                   AppWorld data: gitignored, never publish

For test_normal we only read metadata (difficulty, apps, test count, API-call count from
metadata.json), never answers or solutions, so the test split stays clean.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "appworld_root" / "data"
SEED = 0
EXP1_QUOTA = {1: 6, 2: 8, 3: 6}
EXP2_QUOTA = {1: 7, 2: 6, 3: 7}

# POST APIs that do not change task state (see explanation+plan.md, Section 5.5).
NON_WRITE_POST = {"login", "send_verification_code", "send_password_reset_code",
                  "show_person_balance", "show_people_balance", "complete_task"}


def load_api_routes() -> list[tuple[str, re.Pattern, str]]:
    routes = []
    for f in (DATA / "api_docs" / "standard").glob("*.json"):
        docs = json.loads(f.read_text())
        for api in (docs.values() if isinstance(docs, dict) else docs):
            pattern = re.sub(r"\{[^}]+\}", "[^/]+", api["path"])
            routes.append((api["method"].lower(), re.compile(f"^{pattern}$"), api["api_name"]))
    return routes


def count_writes(api_calls: list[dict], routes) -> int:
    writes = 0
    for call in api_calls:
        method, url = call["method"].lower(), call["url"].split("?")[0]
        if method not in {"post", "patch", "delete"}:
            continue
        name = next((n for m, p, n in routes if m == method and p.match(url)), None)
        if name not in NON_WRITE_POST:
            writes += 1
    return writes


def task_row(task_id: str, split: str, routes) -> dict:
    task_dir = DATA / "tasks" / task_id
    gt = task_dir / "ground_truth"
    meta = json.loads((gt / "metadata.json").read_text())
    is_test = split.startswith("test")
    row = {
        "task_id": task_id,
        "split": split,
        "scenario": task_id.rsplit("_", 1)[0],
        "difficulty": meta["difficulty"],
        "type": "action" if json.loads((gt / "answer.json").read_text()) is None else "QA",
        # test splits ship no required_apps.json, only a count in metadata.json
        "apps": (f"{meta['num_apps']} app(s)" if is_test
                 else "+".join(json.loads((gt / "required_apps.json").read_text()))),
        "distinct_apis": meta["num_apis"],
        "test_blocks": (gt / "evaluation.py").read_text().count("with test("),
        "gt_api_calls": meta["num_api_calls"],
        "gt_write_calls": "" if is_test else count_writes(json.loads((gt / "api_calls.json").read_text()), routes),
        "setup_db_rows": sum(sum(1 for _ in f.open()) for f in (task_dir / "dbs").glob("*.jsonl")),
        "instruction": json.loads((task_dir / "specs.json").read_text())["instruction"],
    }
    return row


def pick(rows: list[dict], quota: dict[int, int], rng: random.Random) -> list[dict]:
    by_difficulty = defaultdict(list)
    for scenario in sorted({r["scenario"] for r in rows}):
        by_difficulty[next(r["difficulty"] for r in rows if r["scenario"] == scenario)].append(scenario)
    chosen = set()
    for level, n in quota.items():
        chosen |= set(rng.sample(by_difficulty[level], min(n, len(by_difficulty[level]))))
    return [r for r in rows if r["scenario"] in chosen]


def markdown_table(rows: list[dict], with_writes: bool) -> str:
    cols = ["task_id", "difficulty", "type", "apps", "distinct_apis", "test_blocks", "gt_api_calls"]
    cols += ["gt_write_calls"] if with_writes else []
    cols += ["setup_db_rows", "instruction"]
    header = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        cells = [str(r[c]) for c in cols]
        instr = r["instruction"].replace("|", "/")
        cells[-1] = instr if len(instr) <= 110 else instr[:107] + "..."
        body += "| " + " | ".join(cells) + " |\n"
    return header + body


def summary(rows: list[dict], with_writes: bool) -> str:
    n = len(rows)
    mean = lambda k: sum(r[k] for r in rows) / n
    line = (f"{n} tasks / {len({r['scenario'] for r in rows})} scenarios; "
            f"difficulty 1/2/3 = {sum(r['difficulty']==1 for r in rows)}/{sum(r['difficulty']==2 for r in rows)}/{sum(r['difficulty']==3 for r in rows)}; "
            f"action {sum(r['type']=='action' for r in rows)}, QA {sum(r['type']=='QA' for r in rows)}; "
            f"test blocks total {sum(r['test_blocks'] for r in rows)} (mean {mean('test_blocks'):.1f}); "
            f"GT API calls mean {mean('gt_api_calls'):.0f}")
    if with_writes:
        line += f"; GT write calls mean {mean('gt_write_calls'):.1f}"
    return line


def main() -> None:
    routes = load_api_routes()
    rows = []
    for split in ["train", "dev", "test_normal", "test_challenge"]:
        for task_id in (DATA / "datasets" / f"{split}.txt").read_text().split():
            rows.append(task_row(task_id, split, routes))

    rng = random.Random(SEED)
    exp1 = pick([r for r in rows if r["split"] in {"train", "dev"}], EXP1_QUOTA, rng)
    exp2 = pick([r for r in rows if r["split"] == "test_normal"], EXP2_QUOTA, rng)

    (ROOT / "configs").mkdir(exist_ok=True)
    (ROOT / "configs" / "exp1_tasks.txt").write_text("\n".join(r["task_id"] for r in exp1) + "\n")
    (ROOT / "configs" / "exp2_tasks.txt").write_text("\n".join(r["task_id"] for r in exp2) + "\n")

    private = ROOT / "private"
    private.mkdir(exist_ok=True)
    with (private / "tasks_all.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    split_lines = []
    for split in ["train", "dev", "test_normal", "test_challenge"]:
        split_rows = [r for r in rows if r["split"] == split]
        split_lines.append(f"- **{split}**: {summary(split_rows, not split.startswith('test'))}")

    (private / "task_table.md").write_text(
        "# Per-task data tables (AppWorld data: do not publish)\n\n"
        "Generated by `scripts/select_tasks.py` (seed 0).\n\n"
        "Columns: `test_blocks` = unit-test blocks in evaluation.py; `gt_api_calls` = API calls the "
        "reference solution makes; `gt_write_calls` = how many of those change state (train/dev only; "
        "test ground truth is not read); `setup_db_rows` = task-specific database setup rows applied "
        "on top of the shared base databases.\n\n"
        "## All splits\n\n" + "\n".join(split_lines) + "\n\n"
        f"## Exp 1 tasks (probe source runs)\n\n{summary(exp1, True)}\n\n{markdown_table(exp1, True)}\n"
        f"## Exp 2 tasks (closed loop, test_normal)\n\n{summary(exp2, False)}\n\n{markdown_table(exp2, False)}"
    )
    print("exp1:", summary(exp1, True))
    print("exp2:", summary(exp2, False))
    for line in split_lines:
        print(line)


if __name__ == "__main__":
    main()
