"""Main runs on Modal CPU containers: RUNS_PER_CONTAINER (task, policy, seed) runs per container call.

Launch (fire-and-forget: all runs are submitted, then your laptop can sleep or disconnect):

    uv run modal run --detach src/modal_runner.py::launch --exp exp2 --tasks-file configs/exp2_tasks.txt \
        --policies C0,C1,C2,C3,C4,C5 --seeds 0 --model qwen3-14b

    uv run modal run --detach src/modal_runner.py::launch --exp exp3_q36 --tasks-file configs/exp3_tasks.txt \
        --policies C0,C1,C3,C1s,C6,C3v,C5b,ORACLE --seeds 0,1 --model qwen36-27b

Check progress (any time, from any machine logged into the workspace):

    uv run modal run src/modal_runner.py::progress --exp exp2

Download results:

    uv run modal volume get receipts-outputs exp2 outputs/

Results land in the Modal Volume "receipts-outputs" at /<exp>/<policy>/seed<k>/<task>.jsonl.
Re-launching the same command skips runs that already finished, so it is also how you
retry runs that crashed or were cut off.
The endpoint URL comes from config.MODEL_URLS[--model]; the proxy token (LLM_API_KEY) from the local .env.
"""

from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APPWORLD_ROOT = "/root/appworld_root"

app = modal.App("receipts-runner")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("appworld==0.1.3.post1", "openai==2.54.0", "python-dotenv==1.2.3")
    .run_commands(
        "appworld install",
        f"mkdir -p {APPWORLD_ROOT} && appworld download data --root {APPWORLD_ROOT}",
    )
    .env({"APPWORLD_ROOT": APPWORLD_ROOT})
    .add_local_python_source("src")
)
outputs = modal.Volume.from_name("receipts-outputs", create_if_missing=True)


RUNS_PER_CONTAINER = 3   # account cap is 100 containers (GPU ones included): 92 runners x 3 = 276 runs in flight


@app.function(
    image=image,
    volumes={"/outputs": outputs},
    secrets=[modal.Secret.from_dotenv(__file__)],
    cpu=1.5,                  # runs mostly wait on the GPU; AppWorld steps are short CPU bursts
    memory=8192,              # ~2.7 GB per run
    timeout=120 * 60,         # thinking runs: ~40 steps x up to ~60 s worst case, run in parallel
    max_containers=92,        # + 3 GPU containers per model = 98 <= the account's 100
    retries=1,
)
def run_batch(items: list[tuple]) -> list[dict]:
    """Runs up to RUNS_PER_CONTAINER independent runs in parallel processes (AppWorld is per process)."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from src.worker import run_item

    outputs.reload()
    results = []
    # A batch may hold more runs than RUNS_PER_CONTAINER (launch_plan --batch-size); the extras queue behind.
    workers = min(len(items), RUNS_PER_CONTAINER)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_item, tuple(item)): item for item in items}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:  # noqa: BLE001 - the others still finish; relaunch retries it
                results.append({"item": futures[future], "error": repr(error)[:500]})
            outputs.commit()
    return results


@app.function(image=image, volumes={"/outputs": outputs}, timeout=10 * 60)
def status(exp: str) -> dict:
    """Counts finished / unfinished run files per policy and seed, plus quick success rates."""
    import json

    from src.agent import is_complete

    outputs.reload()
    summary = {}
    for path in sorted((Path("/outputs") / exp).rglob("*.jsonl")):
        key = f"{path.parent.parent.name}/{path.parent.name}"
        row = summary.setdefault(key, {"finished": 0, "in_progress": 0, "success": 0})
        if is_complete(path):
            row["finished"] += 1
            row["success"] += int(json.loads(path.read_text().strip().splitlines()[-1])["success"])
        else:
            row["in_progress"] += 1
    return summary


@app.local_entrypoint()
def launch(exp: str, tasks_file: str, policies: str = "C0,C1,C2,C3,C4,C5", seeds: str = "0",
           model: str = "qwen3-14b", limit: int = 0):
    from src import config
    assert model in config.MODEL_URLS, f"unknown model {model}; add it to config.MODEL_URLS"
    tasks = (ROOT / tasks_file).read_text().split()
    tasks = tasks[:limit] if limit else tasks
    # Interleave policies and seeds so every arm makes progress at the same rate.
    grid = [(task, policy, int(seed), exp, model)
            for seed in seeds.split(",") for task in tasks for policy in policies.split(",")]
    batches = [grid[i:i + RUNS_PER_CONTAINER] for i in range(0, len(grid), RUNS_PER_CONTAINER)]
    run_batch.spawn_map(batches)
    print(f"submitted {len(grid)} runs ({len(batches)} containers) for '{exp}' on {model}. Track with:\n"
          f"  uv run modal run src/modal_runner.py::progress --exp {exp}")


@app.local_entrypoint()
def launch_plan(plan_file: str, batch_size: int = RUNS_PER_CONTAINER):
    """Submit several grids from ONE app, so all runners share one max_containers (account cap: 100).

    batch_size > RUNS_PER_CONTAINER queues runs inside each container, which lowers the number in flight
    (about 3 * total / batch_size). Used for the second crash relaunch to keep the 27B endpoint unqueued.

    plan_file: JSON list of {"exp", "tasks_file", "policies", "seeds", "model"}. Runs are ordered by
    seed first (all seed-0 runs of every job, then seed 1, ...), so a partial night leaves whole seeds.
    """
    import json

    from src import config
    jobs = json.loads((ROOT / plan_file).read_text())
    grid = []
    for job in jobs:
        assert job["model"] in config.MODEL_URLS, job
        tasks = (ROOT / job["tasks_file"]).read_text().split()
        grid += [(task, policy, int(seed), job["exp"], job["model"])
                 for seed in str(job["seeds"]).split(",") for task in tasks for policy in job["policies"].split(",")]
    order = {}
    for item in grid:  # stable: seed, then interleave jobs round-robin
        order.setdefault(item[2], []).append(item)
    ordered = []
    for seed in sorted(order):
        by_job = {}
        for item in order[seed]:
            by_job.setdefault((item[3], item[4]), []).append(item)
        queues = list(by_job.values())
        while any(queues):
            for q in queues:
                if q:
                    ordered.append(q.pop(0))
    batches = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
    run_batch.spawn_map(batches)
    counts = {}
    for item in ordered:
        counts[(item[3], item[4])] = counts.get((item[3], item[4]), 0) + 1
    for (exp, model), n in counts.items():
        print(f"  {exp:<16} {model:<12} {n} runs")
    print(f"submitted {len(ordered)} runs in {len(batches)} batches")


@app.local_entrypoint()
def progress(exp: str):
    summary = status.remote(exp)
    if not summary:
        print("no run files yet")
    for key, row in summary.items():
        rate = row["success"] / row["finished"] if row["finished"] else 0.0
        print(f"{key:<16} finished {row['finished']:>3}  in progress {row['in_progress']:>3}  success {rate:.2f}")
