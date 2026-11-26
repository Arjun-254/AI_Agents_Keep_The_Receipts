"""One run inside a Modal runner container's worker process (kept free of Modal imports so it spawns cleanly)."""

from __future__ import annotations

from pathlib import Path

MAX_RELAUNCHES = 2


def run_item(item: tuple, out_root: str = "/outputs") -> dict:
    """item = (task_id, policy, seed, exp, model)."""
    from src import config
    from src.agent import is_complete, run_task
    from src.llm import LLM

    import json

    task_id, policy, seed, exp, model = item
    out = Path(out_root) / exp / policy / f"seed{seed}" / f"{task_id}.jsonl"
    if is_complete(out):
        # prereg rule: a harness crash (end_reason "error") is relaunched; crashed attempts are kept as .err1, .err2.
        # Deviation 2 (prereg.md): a second relaunch, so the 27B matrix is complete.
        crashed = json.loads(out.read_text().strip().splitlines()[-1]).get("end_reason") == "error"
        slot = next((out.with_name(f"{out.name}.err{i}") for i in range(1, MAX_RELAUNCHES + 1)
                     if not out.with_name(f"{out.name}.err{i}").exists()), None)
        if not crashed or slot is None:
            return {"task_id": task_id, "policy": policy, "seed": seed, "skipped": True}
        out.rename(slot)
    return run_task(task_id, policy, seed, LLM(base_url=config.MODEL_URLS[model], model=model), out, exp)
