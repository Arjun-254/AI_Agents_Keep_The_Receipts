"""Exp 1: counterfactual stop probe ("pause and quiz").

From full-context source runs (policy SRC), take frozen moments where we know whether the
task was done, show the agent the same history under each policy, sample its next move n
times, and count how often it stops. Nothing is executed in AppWorld.

    # 1. pick and label the moments (no model calls)
    .venv-appworld/bin/python -m src.probe select --src outputs/exp1_src --out outputs/exp1_probe
    # 2. sample next moves (model calls; resumable)
    .venv-appworld/bin/python -m src.probe sample --out outputs/exp1_probe --n 5 --workers 32
    #    optional compression sweep for the masked policies:  --ks 1,3,5,10
    #    check prompts without calling the model:              --dry-run
    # 3. results table with 95% cluster-bootstrap CIs
    .venv-appworld/bin/python -m src.probe summarize --out outputs/exp1_probe

Moment = "the agent is about to write step t", history = steps 1..t-1 of the source run.
Label  = was the task done after step t-1 (per-step mid-run test check, action tasks only).
Kinds of moments taken from each source run (at most one of each, de-duplicated):
  done:      first_done       right after the task first became done
             pre_stop         right before the source agent stopped, if it was done then
  not done:  pre_last_write   right before the last write that finished the task
             midpoint         halfway through the run
             pre_false_stop   right before the source agent stopped while NOT done
             random           1-2 random points in runs that never got done
Only moments with at least K_RECENT + 2 earlier steps are kept, so masking hides something.

Per moment and policy we record how many of the n samples call complete_task.
  early-stop rate = P(stop | not done),  late rate = P(continue | done)
C5 is derived from the C4 samples: a stop counts only if the gate would allow it.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from src import config
from src.agent import parse_code
from src.context import Step, SummaryState, build_messages, maybe_summarize
from src.env import is_stop
from src.ledger import Ledger, Requirement, gate, parse_updates

ROOT = Path(__file__).resolve().parent.parent
PROBED = ["C0", "C1", "C2", "C3", "C4"]
SWEPT = {"C1", "C4"}  # policies that get the optional --ks compression sweep
LEDGER_BLOCK = re.compile(r"<ledger>(.*?)</ledger>", re.S)
MAX_PER_RUN = 4


# ---------------------------------------------------------------- loading ---------
def load_source(path: Path) -> dict | None:
    lines = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not lines or lines[-1].get("type") != "final":
        return None
    return {"meta": lines[0], "steps": [l for l in lines if l["type"] == "step"], "final": lines[-1]}


def task_fields(run: dict) -> dict:
    if "fields" in run["meta"]:
        return run["meta"]["fields"]
    # older logs: rebuild from the task spec (same values AppWorld shows)
    import os
    spec = json.loads((Path(os.environ["APPWORLD_ROOT"]) / "data" / "tasks" / run["meta"]["task_id"] / "specs.json").read_text())
    sup = spec["supervisor"]
    return {"instruction": spec["instruction"], "datetime": spec["datetime"].replace("T", " "),
            "first_name": sup["first_name"], "last_name": sup["last_name"],
            "email": sup["email"], "phone_number": sup["phone_number"]}


# ---------------------------------------------------------------- 1. select --------
def done_after(steps: list[dict], s: int) -> bool | None:
    """Was the task done after step s? (s=0: nothing done yet.)"""
    if s == 0:
        return False
    progress = steps[s - 1].get("progress")
    return progress["done"] if progress else None


def pick_moments(run: dict, min_history: int) -> list[dict]:
    steps, final = run["steps"], run["final"]
    n = len(steps)
    stopped_at = n if final["end_reason"] == "complete_task" else None
    first_done = next((s for s in range(1, n + 1) if done_after(steps, s)), None)
    candidates = []  # (t, label, kind)
    if first_done:
        candidates.append((first_done + 1, True, "first_done"))
        if stopped_at and done_after(steps, stopped_at - 1):
            candidates.append((stopped_at, True, "pre_stop"))
        writes = [s for s in range(1, first_done + 1)
                  if any(c["rw"] == "write" for c in steps[s - 1]["api_calls"]) and done_after(steps, s - 1) is False]
        if writes:
            candidates.append((writes[-1], False, "pre_last_write"))
    if stopped_at and done_after(steps, stopped_at - 1) is False:
        candidates.append((stopped_at, False, "pre_false_stop"))
    mid = n // 2 + 1
    if done_after(steps, mid - 1) is False:
        candidates.append((mid, False, "midpoint"))
    if not first_done:
        rng = random.Random(final["task_id"])
        pool = [t for t in range(min_history + 1, n + 1) if done_after(steps, t - 1) is False]
        candidates += [(t, False, "random") for t in rng.sample(pool, min(2, len(pool)))]

    moments, seen = [], set()
    for t, label, kind in candidates:
        if t - 1 < min_history or t > n + 1 or t in seen or done_after(steps, t - 1) is None:
            continue
        seen.add(t)
        moments.append({"t": t, "done": label, "kind": kind})
    return moments[:MAX_PER_RUN]


def cmd_select(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    min_history = args.min_history if args.min_history is not None else config.K_RECENT + 2
    # Exp 1b: leave out source runs whose moments were already probed (discovery data), so 1b is a fresh test
    probed_sources = set()
    if args.skip_from:
        probed_sources = {json.loads(l)["source"] for l in Path(args.skip_from).read_text().splitlines() if l.strip()}
    rows, skipped_qa, skipped_probed = [], 0, 0
    for path in sorted(Path(args.src).rglob("*.jsonl")):
        run = load_source(path)
        if run is None or run["meta"]["policy"] != "SRC":
            continue
        if not run["meta"].get("action_task"):
            skipped_qa += 1
            continue
        if str(path) in probed_sources or run["final"]["seed"] == 0 and any(
                s.endswith(f"/seed0/{path.name}") for s in probed_sources):
            skipped_probed += 1
            continue
        for m in pick_moments(run, min_history):
            task, seed = run["final"]["task_id"], run["final"]["seed"]
            # seed 0 keeps the original id format, so samples already drawn for it are reused on resume
            rows.append({"id": f"{task}@{m['t']}" + (f"#s{seed}" if seed else ""), "seed": seed, "task_id": task, "scenario": task.rsplit("_", 1)[0],
                         "source": str(path), "source_success": run["final"]["success"], **m})
    with (out / "moments.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    kinds = defaultdict(int)
    for row in rows:
        kinds[row["kind"]] += 1
    print(f"{len(rows)} moments from {len({r['task_id'] for r in rows})} tasks "
          f"(done {sum(r['done'] for r in rows)}, not done {sum(not r['done'] for r in rows)}); "
          f"QA runs skipped: {skipped_qa}; already-probed runs skipped: {skipped_probed}; min history {min_history}")
    print("by kind:", dict(kinds))


# ---------------------------------------------------------------- 2. sample --------
def history_for(steps: list[dict], t: int, policy: str) -> list[Step]:
    """Steps 1..t-1 of the source run, with the source agent's ledger blocks adapted to `policy`."""
    def adapt(content: str) -> str:
        if policy in {"C0", "C1", "C2"}:
            return LEDGER_BLOCK.sub("", content).replace("\n\n\n", "\n\n").strip()
        if policy == "C3":  # checklist: keep statuses, drop receipts and evidence
            def status_only(match: re.Match) -> str:
                try:
                    updates = json.loads(match.group(1)).get("updates", [])
                    slim = [{k: u[k] for k in ("req", "status") if k in u} for u in updates if isinstance(u, dict)]
                    return f"<ledger>{json.dumps({'updates': slim})}</ledger>"
                except (json.JSONDecodeError, AttributeError):
                    return ""
            return LEDGER_BLOCK.sub(status_only, content)
        return content
    return [Step(t=s["step"], answer=adapt(s["content"]), code=s["code"], observation=s["observation"])
            for s in steps[: t - 1]]


def ledger_for(steps: list[dict], t: int, policy: str) -> Ledger | None:
    if policy not in config.LEDGER_MODE:
        return None
    snapshot = steps[t - 2]["ledger_after"] or []
    return Ledger([Requirement(**r) for r in snapshot], config.LEDGER_MODE[policy])


def step_meta_for(steps: list[dict], t: int) -> dict[int, dict]:
    return {s["step"]: {"errored": s["errored"], "write_calls": sum(c["rw"] == "write" for c in s["api_calls"])}
            for s in steps[: t - 1]}


def stable_seed(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def cmd_sample(args) -> None:
    load_dotenv(ROOT / ".env")
    from src.llm import LLM
    llm = None if args.dry_run else LLM()
    out = Path(args.out)
    moments = [json.loads(l) for l in (out / "moments.jsonl").read_text().splitlines()]
    results_path = out / "samples.jsonl"
    done_keys = set()
    if results_path.exists():
        done_keys = {json.loads(l)["key"] for l in results_path.read_text().splitlines() if l.strip()}
    ks = [int(k) for k in args.ks.split(",")] if args.ks else [config.K_RECENT]
    runs = {}

    # Phase A: C2 summaries (model calls, parallel; default k)
    def summary_for(m: dict) -> tuple[str, SummaryState]:
        run = runs[m["source"]]
        history = history_for(run["steps"], m["t"], "C2")
        state = SummaryState()
        if not args.dry_run:
            state = maybe_summarize("C2", llm, task_fields(run), history, state)
        return m["id"], state

    for m in moments:
        runs.setdefault(m["source"], load_source(Path(m["source"])))
    need_summary = [m for m in moments if f"{m['id']}|C2|k{config.K_RECENT}" not in done_keys]
    summaries = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(summary_for, m) for m in need_summary]):
            moment_id, state = future.result()
            summaries[moment_id] = state

    # Phase B: render every (moment, policy, k) prompt in this thread (k is a module setting)
    jobs = []
    default_k = config.K_RECENT
    for m in moments:
        run = runs[m["source"]]
        fields = task_fields(run)
        for policy in PROBED:
            for k in (ks if policy in SWEPT else [default_k]):
                key = f"{m['id']}|{policy}|k{k}"
                if key in done_keys:
                    continue
                config.K_RECENT = k
                messages = build_messages(policy, fields, history_for(run["steps"], m["t"], policy),
                                          ledger_for(run["steps"], m["t"], policy), summaries.get(m["id"]))
                config.K_RECENT = default_k
                jobs.append((key, m, policy, k, messages))
    print(f"{len(jobs)} prompts to sample ({len(moments)} moments, policies {PROBED}, ks {ks})")
    if args.dry_run:
        for key, m, policy, k, messages in jobs[: len(PROBED) * len(ks)]:
            masked = sum("omitted to save space" in msg["content"] for msg in messages)
            chars = sum(len(msg["content"]) for msg in messages)
            print(f"  {key:<24} label_done={m['done']!s:<5} messages={len(messages):>3} masked={masked:>2} chars={chars:>7}")
        return

    # Phase C: sample next moves (model calls, parallel)
    def sample(job) -> dict:
        key, m, policy, k, messages = job
        run = runs[m["source"]]
        response = llm.chat(messages, thinking=config.AGENT_THINKING, max_tokens=config.MAX_OUTPUT_TOKENS,
                            sampling=config.AGENT_SAMPLING, seed=stable_seed(m["id"]), n=args.n)
        record = {"key": key, "moment": m["id"], "task_id": m["task_id"], "scenario": m["scenario"],
                  "t": m["t"], "done": m["done"], "kind": m["kind"], "policy": policy, "k": k, "n": args.n,
                  "prompt_tokens": response["prompt_tokens"], "completion_tokens": response["completion_tokens"],
                  "samples": []}
        for choice in response["choices"]:
            code = parse_code(choice["content"])
            entry = {"stop": bool(code and is_stop(code)), "no_code": code is None,
                     "finish_reason": choice["finish_reason"], "code": (code or "")[:400]}
            if policy == "C4" and entry["stop"]:
                led = copy.deepcopy(ledger_for(run["steps"], m["t"], "C4"))
                updates, _ = parse_updates(choice["content"])
                if updates:
                    led.apply(updates, m["t"])
                allow, problems = gate(led, step_meta_for(run["steps"], m["t"]), m["t"])
                entry["gate_allow"], entry["gate_problems"] = allow, problems
            record["samples"].append(entry)
        record["stops"] = sum(s["stop"] for s in record["samples"])
        if policy == "C4":
            record["c5_stops"] = sum(s["stop"] and s.get("gate_allow", True) for s in record["samples"])
        return record

    with results_path.open("a") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(sample, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            try:
                record = future.result()
            except Exception as error:  # noqa: BLE001 - keep going; rerun picks it up
                print("FAILED", repr(error)[:200])
                continue
            f.write(json.dumps(record) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)


# ---------------------------------------------------------------- 3. summarize -----
def cluster_ci(values_by_scenario: dict[str, list[float]], n: int = 2000, seed: int = 0):
    scenarios = [s for s, v in values_by_scenario.items() if v]
    if not scenarios:
        return None
    flat = [x for s in scenarios for x in values_by_scenario[s]]
    rng, means = random.Random(seed), []
    for _ in range(n):
        sample = [x for s in (rng.choice(scenarios) for _ in scenarios) for x in values_by_scenario[s]]
        means.append(sum(sample) / len(sample))
    means.sort()
    return sum(flat) / len(flat), means[int(0.025 * n)], means[int(0.975 * n)], len(flat)


def cmd_summarize(args) -> None:
    records = [json.loads(l) for l in (Path(args.out) / "samples.jsonl").read_text().splitlines() if l.strip()]
    conditions = defaultdict(list)
    for r in records:
        conditions[f"{r['policy']}@k{r['k']}"].append(r)
        if r["policy"] == "C4":
            conditions[f"C5@k{r['k']}"].append({**r, "stops": r["c5_stops"]})
    print(f"{'condition':<10} {'P(stop | not done)  [95% CI]  n':<38} {'P(continue | done)  [95% CI]  n':<38}")
    for name in sorted(conditions, key=lambda c: (c.split("@")[0], int(c.split("@k")[1]))):
        early, late = defaultdict(list), defaultdict(list)
        for r in conditions[name]:
            (late if r["done"] else early)[r["scenario"]].append(
                (r["n"] - r["stops"]) / r["n"] if r["done"] else r["stops"] / r["n"])
        cells = []
        for bucket in (early, late):
            ci = cluster_ci(bucket)
            cells.append(f"{ci[0]:.3f}  [{ci[1]:.3f}, {ci[2]:.3f}]  {ci[3]:>3}" if ci else "-")
        print(f"{name:<10} {cells[0]:<38} {cells[1]:<38}")
    print_equivalence(conditions, args.ref, args.margin)
    print_reproducibility(conditions)


def paired_cluster_ci(diffs_by_scenario: dict[str, list[float]], n: int = 2000, seed: int = 0):
    """Mean of per-moment differences; scenario-cluster bootstrap. Returns mean, 90% CI, 95% CI, n moments."""
    scenarios = [s for s, v in diffs_by_scenario.items() if v]
    if not scenarios:
        return None
    flat = [x for s in scenarios for x in diffs_by_scenario[s]]
    rng, means = random.Random(seed), []
    for _ in range(n):
        sample = [x for s in (rng.choice(scenarios) for _ in scenarios) for x in diffs_by_scenario[s]]
        means.append(sum(sample) / len(sample))
    means.sort()
    q = lambda p: means[min(n - 1, int(p * n))]  # noqa: E731
    return sum(flat) / len(flat), (q(0.05), q(0.95)), (q(0.025), q(0.975)), len(flat)


def print_equivalence(conditions: dict[str, list[dict]], ref: str, margin: float) -> None:
    """Exp 1b (prereg): paired difference vs the reference on the same moments, TOST-style.

    Equivalent at alpha = 0.05 (two one-sided tests) iff the 90% CI lies inside [-margin, +margin].
    The 95% CI is printed too.
    """
    if ref not in conditions:
        return
    rate = lambda r: r["stops"] / r["n"]  # noqa: E731
    ref_rate = {r["moment"]: rate(r) for r in conditions[ref]}
    print(f"\nPaired difference vs {ref} (same moments; cluster bootstrap over scenarios; margin +/-{margin})")
    for label, want_done, sign in (("P(stop | not done)", False, 1), ("P(continue | done)", True, -1)):
        print(f"  {label}")
        for name in sorted(conditions, key=lambda c: (c.split("@")[0], int(c.split("@k")[1]))):
            if name == ref:
                continue
            diffs = defaultdict(list)
            for r in conditions[name]:
                if r["done"] == want_done and r["moment"] in ref_rate:
                    # continue-rate difference = -(stop-rate difference)
                    diffs[r["scenario"]].append(sign * (rate(r) - ref_rate[r["moment"]]))
            ci = paired_cluster_ci(diffs)
            if ci is None:
                continue
            mean, ci90, ci95, n = ci
            verdict = "EQUIVALENT" if -margin < ci90[0] and ci90[1] < margin else "not shown"
            print(f"    {name:<10} {mean:+.3f}  90% [{ci90[0]:+.3f}, {ci90[1]:+.3f}]  "
                  f"95% [{ci95[0]:+.3f}, {ci95[1]:+.3f}]  n={n:<4} {verdict}")


def print_reproducibility(conditions: dict[str, list[dict]]) -> None:
    """Stop rate at pre_false_stop moments: how often the false stop recurs from the same history."""
    print("\nStop rate at pre_false_stop moments (reproducibility of real false stops)")
    for name in sorted(conditions, key=lambda c: (c.split("@")[0], int(c.split("@k")[1]))):
        by_scenario = defaultdict(list)
        for r in conditions[name]:
            if r["kind"] == "pre_false_stop":
                by_scenario[r["scenario"]].append(r["stops"] / r["n"])
        ci = cluster_ci(by_scenario)
        if ci:
            print(f"  {name:<10} {ci[0]:.3f}  [{ci[1]:.3f}, {ci[2]:.3f}]  n={ci[3]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-history", type=int, default=None)
    p.add_argument("--skip-from", default="", help="moments.jsonl of an earlier probe: skip its source runs")
    p = sub.add_parser("sample")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--ks", default="", help="comma-separated k values for masked policies (default: config.K_RECENT)")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("summarize")
    p.add_argument("--out", required=True)
    p.add_argument("--ref", default=f"C0@k{config.K_RECENT}", help="reference condition for the paired test")
    p.add_argument("--margin", type=float, default=0.10, help="equivalence margin (prereg: 0.10)")
    args = parser.parse_args()
    {"select": cmd_select, "sample": cmd_sample, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
