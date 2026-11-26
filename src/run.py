"""Run a grid of (task, policy, seed) locally with a process pool. Use for smoke tests.

    .venv-appworld/bin/python -m src.run --exp smoke --tasks configs/exp2_tasks.txt --limit 2 \
        --policies C0,C1,C2,C3,C4,C5 --workers 6

Outputs: outputs/<exp>/<policy>/seed<k>/<task_id>.jsonl. Finished runs are skipped on re-launch.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def _one(task_id: str, policy: str, seed: int, exp: str, out_root: str, fake: bool) -> dict:
    load_dotenv(ROOT / ".env")
    os.environ.setdefault("APPWORLD_ROOT", str(ROOT / "appworld_root"))
    from src.agent import run_task
    if fake:
        from tests.fake_llm import ScriptedLLM
        llm = ScriptedLLM(task_id, policy)
    else:
        from src.llm import LLM
        llm = LLM()
    out = Path(out_root) / exp / policy / f"seed{seed}" / f"{task_id}.jsonl"
    return run_task(task_id, policy, seed, llm, out, exp)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--tasks", required=True, help="file with one task id per line, or comma-separated ids")
    parser.add_argument("--policies", default="C0,C1,C2,C3,C4,C5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    parser.add_argument("--fake-llm", action="store_true", help="scripted LLM (tests/fake_llm.py), no GPU")
    args = parser.parse_args()

    tasks = Path(args.tasks).read_text().split() if Path(args.tasks).exists() else args.tasks.split(",")
    tasks = tasks[: args.limit] if args.limit else tasks
    from src.agent import is_complete
    grid = [(t, p) for p in args.policies.split(",") for t in tasks
            if not is_complete(Path(args.out) / args.exp / p / f"seed{args.seed}" / f"{t}.jsonl")]
    print(f"{len(grid)} runs to do")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_one, t, p, args.seed, args.exp, args.out, args.fake_llm): (t, p) for t, p in grid}
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception as error:  # noqa: BLE001
                print("FAILED", futures[future], repr(error), flush=True)


if __name__ == "__main__":
    main()
