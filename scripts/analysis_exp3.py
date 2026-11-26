"""Secondary (exploratory) analyses for results.md, both models. No model calls.

    .venv-appworld/bin/python scripts/analysis_exp3.py > outputs/exp3_secondary.txt
Sections: per-seed success, action vs QA, difficulty, exploratory pairwise tests, what happens after a
rejection, how runs end, solved-task overlap between models, and Exp 1b stop rates by moment kind.
Task difficulty and type come from private/tasks_all.csv (task metadata only, no solutions).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import load_run, mean, paired_bootstrap  # noqa: E402

MODELS = [("exp3", "Qwen3-14B"), ("exp3_q36", "Qwen3.6-27B")]
ARMS = ["C0", "C1", "C3", "C1s", "C6", "C3v", "C5b", "ORACLE"]
GATED = ["C6", "C3v", "C5b", "ORACLE"]
META = {r["task_id"]: r for r in csv.DictReader((ROOT / "private" / "tasks_all.csv").open())}


def rows_for(exp: str) -> list[dict]:
    rows = [r for p in sorted((ROOT / "outputs" / exp).glob("*/seed*/*.jsonl")) if (r := load_run(p))]
    for r in rows:
        r["difficulty"] = int(META[r["task_id"]]["difficulty"])
        r["type"] = META[r["task_id"]]["type"]
    return [r for r in rows if not r["error"]]


def table(title: str, rows: list[dict], group, groups: list, metric: str = "success") -> None:
    print(f"\n{title}")
    print(f"  {'arm':<8}" + "".join(f"{str(g):>12}" for g in groups))
    for arm in ARMS:
        cells = []
        for g in groups:
            sub = [r[metric] for r in rows if r["policy"] == arm and group(r) == g]
            cells.append(f"{mean(sub):>8.3f} ({len(sub):>3})" if sub else f"{'-':>12}")
        print(f"  {arm:<8}" + "".join(cells))


def after_rejection(exp: str) -> None:
    """Runs whose first enforced rejection was correct (task not done at the stop attempt): how did they end?"""
    print(f"\nAfter the first correct rejection (task really not done), how the run ended  [{exp}]")
    print(f"  {'arm':<8}{'runs':>6}{'success':>9}{'false succ':>11}{'step cap':>9}{'gave up':>8}{'restop next':>12}")
    for arm in GATED:
        ends, restop = Counter(), 0
        for p in sorted((ROOT / "outputs" / exp / arm).glob("seed*/*.jsonl")):
            lines = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            final = lines[-1]
            if final.get("type") != "final" or final["end_reason"] == "error":
                continue
            steps = {s["step"]: s for s in lines if s.get("type") == "step"}
            first = next((s for s in steps.values() if s.get("blocked") and (s.get("gate") or {}).get("mode") != "standalone"), None)
            if not first or first["gate"].get("done_at_attempt") is not False:
                continue
            restop += int(bool(steps.get(first["step"] + 1, {}).get("is_stop")))
            if final["success"]:
                ends["success"] += 1
            elif final["end_reason"] == "complete_task":
                ends["false"] += 1
            elif final["end_reason"] in {"step_cap", "context_overflow"}:
                ends["cap"] += 1
            else:
                ends["gave_up"] += 1
        n = sum(ends.values())
        if n:
            print(f"  {arm:<8}{n:>6}{ends['success'] / n:>9.2f}{ends['false'] / n:>11.2f}{ends['cap'] / n:>9.2f}"
                  f"{ends['gave_up'] / n:>8.2f}{restop / n:>12.2f}")


def oracle_decomposition(exp: str) -> None:
    """ORACLE and C1s share the prompt until the oracle fires, so only rejected runs can show its causal effect."""
    agg = {True: [0, 0, 0], False: [0, 0, 0]}
    first_same = 0
    for p in sorted((ROOT / "outputs" / exp / "ORACLE").glob("seed*/*.jsonl")):
        lo = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        lc = [json.loads(line) for line in Path(str(p).replace("/ORACLE/", "/C1s/")).read_text().splitlines() if line.strip()]
        if lo[-1]["end_reason"] == "error" or lc[-1]["end_reason"] == "error":
            continue
        fired = any(s.get("blocked") and (s.get("gate") or {}).get("mode") != "standalone" for s in lo if s.get("type") == "step")
        first_same += lo[1].get("code") == lc[1].get("code")
        a = agg[fired]
        a[0] += 1
        a[1] += lo[-1]["success"]
        a[2] += lc[-1]["success"]
    total = sum(v[0] for v in agg.values())
    print(f"\nORACLE - C1s split by whether the oracle fired  [{exp}]  (identical first step: {first_same}/{total})")
    for fired, (k, o, c) in agg.items():
        print(f"  {'oracle fired' if fired else 'never fired':<13} pairs {k:>4}  ORACLE successes {o:>4}  C1s successes {c:>4}"
              f"  share of the diff {(o - c) / total:+.3f}")


def ends(rows: list[dict], model: str) -> None:
    print(f"\nHow runs end (share of runs)  [{model}]")
    cols = ["success", "premature", "wrong_answer", "gave_up", "missed_closure"]
    print(f"  {'arm':<8}" + "".join(f"{c:>15}" for c in cols))
    for arm in ARMS:
        sub = [r for r in rows if r["policy"] == arm]
        print(f"  {arm:<8}" + "".join(f"{mean(r[c] for r in sub):>15.3f}" for c in cols))


def probe_by_kind(out: str, model: str) -> None:
    by = defaultdict(lambda: [0, 0])
    kinds = Counter()
    for line in (ROOT / "outputs" / out / "samples.jsonl").open():
        r = json.loads(line)
        cond = f"{r['policy']}@k{r['k']}" if r["policy"] != "C0" else "C0@k5"
        if cond not in {"C0@k5", "C1@k5", "C3@k5", "C4@k5"}:
            continue
        s = r["samples"]
        by[(r["kind"], cond)][0] += sum(x["stop"] for x in s)
        by[(r["kind"], cond)][1] += len(s)
        # C5 = C4 samples that the gate allows
        if cond == "C4@k5":
            by[(r["kind"], "C5@k5")][0] += sum(x["stop"] and x.get("gate_allow", False) for x in s)
            by[(r["kind"], "C5@k5")][1] += len(s)
            kinds[r["kind"]] += 1
    conds = ["C0@k5", "C1@k5", "C3@k5", "C4@k5", "C5@k5"]
    print(f"\nExp 1b stop rate by moment kind  [{model}; {out}]  (moments in brackets)")
    print(f"  {'kind':<16}" + "".join(f"{c:>9}" for c in conds))
    for kind in ["pre_false_stop", "random", "midpoint", "pre_last_write", "first_done", "pre_stop"]:
        if kinds[kind]:
            print(f"  {kind + f' [{kinds[kind]}]':<16}" + "".join(
                f"{by[(kind, c)][0] / by[(kind, c)][1]:>9.2f}" if by[(kind, c)][1] else f"{'-':>9}" for c in conds))


def main() -> None:
    data = {model: rows_for(exp) for exp, model in MODELS}
    for (exp, model) in MODELS:
        rows = data[model]
        print(f"\n{'=' * 20} {model} ({exp}): {len(rows)} runs {'=' * 20}")
        seeds = sorted({r["seed"] for r in rows})
        table("Success by seed", rows, lambda r: r["seed"], seeds)
        table("Success by task type", rows, lambda r: r["type"], ["action", "QA"])
        table("Premature by task type", rows, lambda r: r["type"], ["action", "QA"], "premature")
        table("Success by difficulty", rows, lambda r: r["difficulty"], [1, 2, 3])
        ends(rows, model)
        print("\nExploratory paired tests (uncorrected; 95% cluster-bootstrap CI)")
        for a, b in [("C3v", "C6"), ("C5b", "C3v"), ("C1s", "C1"), ("C3", "C1"), ("C1", "C0"), ("C0", "C1s")]:
            for m in ["success", "premature", "gave_up"]:
                ci = paired_bootstrap(rows, m, a, b)
                print(f"  {m:<10} {a} - {b}: {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]  p={ci[3]:.3f}")
        after_rejection(exp)
        oracle_decomposition(exp)

    print(f"\n{'=' * 20} Model comparison {'=' * 20}")
    solved = {m: defaultdict(list) for m in data}
    for m, rows in data.items():
        for r in rows:
            solved[m][(r["task_id"], r["policy"])].append(r["success"])
    for arm in ARMS:
        keys = [k for k in solved["Qwen3-14B"] if k[1] == arm]
        small = {k[0] for k in keys if mean(solved["Qwen3-14B"][k]) >= 0.5}
        big = {k[0] for (t, a), v in solved["Qwen3.6-27B"].items() if a == arm and mean(v) >= 0.5 for k in [(t, a)]}
        print(f"  {arm:<8} tasks solved (majority of seeds): 14B {len(small):>3}, 27B {len(big):>3}, "
              f"both {len(small & big):>3}, 14B only {len(small - big):>2}")
    probe_by_kind("exp1b_probe", "Qwen3-14B")
    probe_by_kind("exp1b_probe_q36", "Qwen3.6-27B")


if __name__ == "__main__":
    main()
