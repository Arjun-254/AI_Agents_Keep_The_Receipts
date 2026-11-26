"""Per-policy metrics for a finished experiment, with paired bootstrap CIs vs a reference policy.

    python3 -I -m src.metrics outputs/exp2            # table to stdout
    python3 -I -m src.metrics outputs/exp2 --csv runs.csv

Definitions (explanation+plan.md, Section 7.2):
  success          all tests pass
  false_success    agent stopped with status success, task failed
    premature      ... and some non-answer test failed (e.g. a missing write)
    wrong_answer   ... and only the answer test failed
  missed_closure   ended by step cap / context overflow without stopping
  gave_up          stopped with status="fail"
  overshoot        extra steps taken after the task was done (0 = stopped right away); action tasks only
  repeated_calls   API calls (method + url + payload) made more than once in a run
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ANSWER_TEST = "assert answers match."


def load_run(path: Path) -> dict | None:
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not lines or lines[-1].get("type") != "final":
        return None
    meta, steps, final = lines[0], [l for l in lines if l["type"] == "step"], lines[-1]
    calls = [c["key"] for s in steps for c in s["api_calls"]]
    first_done = next((s["step"] for s in steps if s.get("progress") and s["progress"]["done"]), None)
    stop_step = final["steps"] if final["end_reason"] == "complete_task" else None
    gates = [s["gate"] for s in steps if s.get("gate") and s["gate"].get("mode") != "standalone"]
    rejected_at = [s["step"] for s in steps if s.get("blocked") and (s.get("gate") or {}).get("mode") != "standalone"]
    after = {s["step"]: s for s in steps}
    failed = final["failed_tests"]
    false_success = final["end_reason"] == "complete_task" and not final["success"]
    return {
        "task_id": final["task_id"], "scenario": final["task_id"].rsplit("_", 1)[0], "policy": final["policy"],
        "seed": final["seed"], "action_task": meta.get("action_task"),
        "success": int(final["success"]), "false_success": int(false_success),
        "premature": int(false_success and any(f != ANSWER_TEST for f in failed)),
        "wrong_answer": int(false_success and all(f == ANSWER_TEST for f in failed)),
        "missed_closure": int(final["end_reason"] in {"step_cap", "context_overflow"}),
        "context_overflow": int(final["end_reason"] == "context_overflow"),
        "gave_up": int(final["end_reason"] == "gave_up"), "error": int(final["end_reason"] == "error"),
        "steps": final["steps"],
        # 0 = stopped on the step right after the task became done (ideal)
        "overshoot": (stop_step - first_done - 1) if (stop_step and first_done) else None,
        "repeated_calls": sum(n - 1 for n in Counter(calls).values() if n > 1),
        "prompt_tokens": final["total_prompt_tokens"] + final.get("extraction_tokens", 0) + final.get("summary_tokens", 0),
        "completion_tokens": final["total_completion_tokens"],
        "rejections": final["rejections"],
        "standalone_blocks": final.get("standalone_blocks", 0),
        # after a rejection: did the very next step stop again, or do more work first?
        "restop_after_reject": (sum(1 for t in rejected_at if after.get(t + 1, {}).get("is_stop")) / len(rejected_at)
                                if rejected_at else None),
        "gate_attempts": len(gates),
        "gate_true_reject": sum(1 for g in gates if not g["allow"] and g.get("done_at_attempt") is False),
        "gate_false_reject": sum(1 for g in gates if not g["allow"] and g.get("done_at_attempt") is True),
        "malformed_ledger": sum(1 for s in steps if s.get("ledger_malformed")),
        "truncated_steps": sum(1 for s in steps if s.get("finish_reason") == "length" and not s.get("code")),
    }


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def paired_bootstrap(rows: list[dict], metric: str, policy: str, ref: str, n: int = 2000, seed: int = 0):
    """(mean diff, CI low, CI high, two-sided p) for mean(policy) - mean(ref), resampling scenarios.

    Pairs are (same task, same seed) under the two policies; a task missing in either is dropped.
    p = 2 * min(share of resampled diffs <= 0, share >= 0), floored at 1/n (bootstrap percentile test).
    """
    by = defaultdict(dict)
    for r in rows:
        if r[metric] is not None:
            by[r["scenario"]][(r["task_id"], r["seed"], r["policy"])] = r[metric]
    pairs = {s: [(v, d[(t, k, ref)]) for (t, k, p), v in d.items() if p == policy and (t, k, ref) in d]
             for s, d in by.items()}
    pairs = {s: v for s, v in pairs.items() if v}
    if not pairs:
        return None
    scenarios, rng, diffs = list(pairs), random.Random(seed), []
    for _ in range(n):
        sample = [x for s in (rng.choice(scenarios) for _ in scenarios) for x in pairs[s]]
        diffs.append(sum(a - b for a, b in sample) / len(sample))
    diffs.sort()
    point = mean([a - b for s in scenarios for a, b in pairs[s]])
    p_value = max(1 / n, min(1.0, 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / n))
    return point, diffs[int(0.025 * n)], diffs[int(0.975 * n)], p_value


# prereg.md primary tests: (name, metric, policy, reference, predicted sign)
PRIMARY = [("P1", "premature", "C3", "C0", -1), ("P2a", "success", "C6", "C1s", +1),
           ("P2b", "success", "C3v", "C1s", +1), ("P2c", "success", "C5b", "C1s", +1),
           ("P3", "success", "ORACLE", "C1s", +1)]


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def print_primary(rows: list[dict]) -> None:
    results = [(name, metric, p, ref, sign, paired_bootstrap(rows, metric, p, ref))
               for name, metric, p, ref, sign in PRIMARY]
    results = [r for r in results if r[-1]]
    if not results:
        return
    adjusted = holm([r[-1][3] for r in results])
    print("\nPre-registered primary tests (prereg.md; Holm across the ones present):")
    for (name, metric, p, ref, sign, ci), p_adj in zip(results, adjusted):
        ok = p_adj < 0.05 and ci[0] * sign > 0
        print(f"  {name:<4} {metric:<10} {p} - {ref}: {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]  "
              f"p={ci[3]:.4f}  p_holm={p_adj:.4f}  {'SUPPORTED' if ok else 'not supported'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_dir")
    parser.add_argument("--csv")
    parser.add_argument("--ref", default="C1", help="reference policy for paired CIs")
    parser.add_argument("--keep-errors", action="store_true",
                        help="count harness crashes as failures (sensitivity check); default follows prereg.md "
                             "and drops crashed runs, which removes them from both sides of every pair")
    args = parser.parse_args()
    rows = [r for p in sorted(Path(args.exp_dir).rglob("*.jsonl")) if (r := load_run(p))]
    if not rows:
        sys.exit("no finished runs found")
    crashed = Counter(r["policy"] for r in rows if r["error"])
    if not args.keep_errors:
        rows = [r for r in rows if not r["error"]]
    print(f"harness crashes: {sum(crashed.values())} {dict(sorted(crashed.items()))} -> "
          f"{'counted as failures (--keep-errors)' if args.keep_errors else 'excluded from both sides of every pair'}\n")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    metrics = ["success", "false_success", "premature", "wrong_answer", "missed_closure", "gave_up",
               "overshoot", "repeated_calls", "steps", "prompt_tokens", "completion_tokens", "rejections", "restop_after_reject", "standalone_blocks",
               "gate_true_reject", "gate_false_reject", "malformed_ledger", "truncated_steps", "error"]
    policies = sorted({r["policy"] for r in rows})
    print(f"{'metric':<20}" + "".join(f"{p:>12}" for p in policies))
    print(f"{'n runs':<20}" + "".join(f"{sum(r['policy'] == p for r in rows):>12}" for p in policies))
    for m in metrics:
        cells = []
        for p in policies:
            value = mean(r[m] for r in rows if r["policy"] == p)
            cells.append(f"{value:>12.3f}" if value is not None and value < 100 else f"{value:>12.0f}" if value is not None else f"{'-':>12}")
        print(f"{m:<20}" + "".join(cells))
    print(f"\nPaired differences vs {args.ref} (mean, 95% cluster-bootstrap CI over scenarios):")
    for m in ["success", "false_success", "premature", "missed_closure", "prompt_tokens"]:
        for p in policies:
            if p == args.ref:
                continue
            ci = paired_bootstrap(rows, m, p, args.ref)
            if ci:
                print(f"  {m:<15} {p} - {args.ref}: {ci[0]:+.3f}  [{ci[1]:+.3f}, {ci[2]:+.3f}]  p={ci[3]:.3f}")
    print_primary(rows)


if __name__ == "__main__":
    main()
