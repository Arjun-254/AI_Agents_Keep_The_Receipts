"""Poster / report figures (besides figures/models_by_strategy.*, made by fig_models.py).

    uv run --no-project --with matplotlib python scripts/fig_poster.py
Writes, each as .png (300 dpi) + .pdf + .csv (the numbers behind it):
  figures/outcomes          how runs end, per arm, both models (Exp 3)
  figures/equivalence       Exp 1b: every memory format vs full context, P(stop | not done), 90% CI, +/-0.10 margin
  figures/recovery          after a correct "not done" rejection, how the run ends (Exp 3)
  figures/primary_tests     the five pre-registered tests, both models, 95% CI
Colours: models keep blue (14B) / orange (27B) everywhere. Outcome colours were checked with the dataviz
validator (adjacent pairs pass in this stacking order; aqua beside red in `recovery` carries direct labels).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import PRIMARY, holm, load_run, paired_bootstrap  # noqa: E402


def paired_cluster_ci(diffs_by_scenario: dict[str, list[float]], n: int = 2000, seed: int = 0):
    """Same as src.probe.paired_cluster_ci (copied: src.probe imports appworld, absent in the plotting env)."""
    import random
    scenarios = [s for s, v in diffs_by_scenario.items() if v]
    flat = [x for s in scenarios for x in diffs_by_scenario[s]]
    rng, means = random.Random(seed), []
    for _ in range(n):
        sample = [x for s in (rng.choice(scenarios) for _ in scenarios) for x in diffs_by_scenario[s]]
        means.append(sum(sample) / len(sample))
    means.sort()
    q = lambda p: means[min(n - 1, int(p * n))]  # noqa: E731
    return sum(flat) / len(flat), (q(0.05), q(0.95)), (q(0.025), q(0.975)), len(flat)


import os
BARE = os.environ.get("BARE") == "1"  # poster versions: no title or caption, bigger text, figures/poster/
OUT = ROOT / "figures" / ("poster" if BARE else "")
MODELS = [("exp3", "Qwen3-14B"), ("exp3_q36", "Qwen3.6-27B")]
PROBES = [("exp1b_probe", "Qwen3-14B"), ("exp1b_probe_q36", "Qwen3.6-27B")]
MODEL_COLOR = {"Qwen3-14B": "#2a78d6", "Qwen3.6-27B": "#eb6834"}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
OUTCOME = [  # stacking order matters for colour-blind separation (validated)
    ("success", "Success", "#1baf7a"),
    ("wrong_answer", "Wrong answer", "#6250d6"),
    ("premature", "Premature stop", "#e34948"),
    ("gave_up", "Gave up", "#eda100"),
    ("missed_closure", "Ran out of steps", "#e87ba4"),
]
ARMS = [("C0", "C0 full context"), ("C1", "C1 masking"), ("C3", "C3 checklist"), ("C1s", "C1s standalone stop"),
        ("C6", "C6 verify nudge"), ("C3v", "C3v checklist + verify"), ("C5b", "C5b receipts + verify"),
        ("ORACLE", "ORACLE true signal")]
GATED = [("C6", "C6 verify nudge"), ("C3v", "C3v checklist + verify"), ("C5b", "C5b receipts + verify"),
         ("ORACLE", "ORACLE true signal")]


def style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15 if BARE else 11, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK,
                         "axes.titlecolor": INK})


def clean(ax, grid_axis: str = "x") -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def title(fig, text: str, sub: str) -> None:
    if BARE:
        return
    fig.suptitle(text, x=0.01, y=0.995, ha="left", va="top", color=INK, fontsize=14, fontweight="bold")
    fig.text(0.01, 0.005, sub, color=INK_2, fontsize=9, va="bottom")


def save(fig, name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor=SURFACE, **({"bbox_inches": "tight", "pad_inches": 0.08} if BARE else {}))
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.close(fig)
    print(f"wrote figures/{name}.png/.pdf/.csv")


def runs(exp: str) -> list[dict]:
    rows = [r for p in sorted((ROOT / "outputs" / exp).glob("*/seed*/*.jsonl")) if (r := load_run(p))]
    return [r for r in rows if not r["error"]]


def stacked(ax, labels: list[str], shares: list[dict], keys, min_label: float = 0.06) -> None:
    ys = list(range(len(labels)))[::-1]
    for y, share in zip(ys, shares):
        left = 0.0
        for key, _, color in keys:
            w = share.get(key, 0.0)
            if w <= 0:
                continue
            ax.barh(y, w, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=2)
            if w >= min_label:
                ax.text(left + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=8.5,
                        color="white" if key in {"wrong_answer", "premature"} else INK)
            left += w
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    clean(ax)


# ---------------------------------------------------------------- 1. how runs end
def fig_outcomes() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, facecolor=SURFACE)
    table = []
    for ax, (exp, model) in zip(axes, MODELS):
        rows = runs(exp)
        shares = []
        for arm, _ in ARMS:
            sub = [r for r in rows if r["policy"] == arm]
            share = {k: sum(r[k] for r in sub) / len(sub) for k, _, _ in OUTCOME}
            shares.append(share)
            table.append({"model": model, "arm": arm, "runs": len(sub), **{k: round(v, 3) for k, v in share.items()}})
        stacked(ax, [label for _, label in ARMS], shares, OUTCOME)
        ax.set_title(model, loc="left", fontsize=12, pad=8, color=MODEL_COLOR[model], fontweight="bold")
    handles = [Patch(color=c, label=label) for _, label, c in OUTCOME]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.935), ncol=5, frameon=False,
               fontsize=9.5, labelcolor=INK)
    title(fig, "Premature stopping is the main failure; the strategy barely changes the mix",
          "Exp 3: 108 unseen AppWorld tasks; 14B 3 seeds (324 runs per arm), 27B 2 seeds (216 per arm). "
          "Premature stop = claimed done while a required change was missing.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.subplots_adjust(top=0.80)
    save(fig, "outcomes", table)


# ---------------------------------------------------------------- 2. probe equivalence
EQ_CONDS = [("C1@k1", "Masking, last 1 step"), ("C1@k3", "Masking, last 3 steps"), ("C1@k5", "Masking, last 5 steps"),
            ("C1@k10", "Masking, last 10 steps"), ("C2@k5", "LLM summary"), ("C3@k5", "Status checklist"),
            ("C4@k1", "Receipt ledger, k=1"), ("C4@k5", "Receipt ledger, k=5"), ("C4@k10", "Receipt ledger, k=10"),
            ("C5@k5", "Ledger + receipt gate")]


def probe_conditions(out: str) -> dict[str, list[dict]]:
    conds = defaultdict(list)
    for line in (ROOT / "outputs" / out / "samples.jsonl").open():
        r = json.loads(line)
        conds[f"{r['policy']}@k{r['k']}"].append(r)
        if r["policy"] == "C4":
            conds[f"C5@k{r['k']}"].append({**r, "stops": r["c5_stops"]})
    return conds


PLAIN_EQ = {"C1@k1": "Sees last 1 step only", "C1@k3": "Sees last 3 steps", "C1@k5": "Sees last 5 steps",
            "C1@k10": "Sees last 10 steps", "C2@k5": "Sees a summary", "C3@k5": "Sees a to-do checklist",
            "C4@k1": "Receipts + last 1 step", "C4@k5": "Receipts + last 5 steps", "C4@k10": "Receipts + last 10 steps",
            "C5@k5": "Receipts + checker"}


def fig_equivalence(margin: float = 0.10) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 6.4) if BARE else (10, 5.6), facecolor=SURFACE)
    ys = list(range(len(EQ_CONDS)))[::-1]
    offset = {"Qwen3-14B": 0.14, "Qwen3.6-27B": -0.14}
    ax.axvspan(-margin, margin, color="#f0efec", zorder=0)
    ax.axvline(0, color=INK_2, lw=1, zorder=1)
    ax.axhline(0.5, color=GRID, lw=1)
    table = []
    for out, model in PROBES:
        conds = probe_conditions(out)
        ref = {r["moment"]: r["stops"] / r["n"] for r in conds["C0@k5"] if not r["done"]}
        for y, (cond, _) in zip(ys, EQ_CONDS):
            diffs = defaultdict(list)
            for r in conds[cond]:
                if not r["done"] and r["moment"] in ref:
                    diffs[r["scenario"]].append(r["stops"] / r["n"] - ref[r["moment"]])
            mean, ci90, ci95, n = paired_cluster_ci(diffs)
            yy = y + offset[model]
            ax.plot(ci90, [yy, yy], color=MODEL_COLOR[model], lw=2.5, solid_capstyle="round", zorder=2)
            ax.scatter([mean], [yy], s=60, color=MODEL_COLOR[model], edgecolor=SURFACE, linewidth=1.8, zorder=3)
            equivalent = -margin < ci90[0] and ci90[1] < margin
            table.append({"model": model, "condition": cond, "diff_vs_full_context": round(mean, 3),
                          "ci90_low": round(ci90[0], 3), "ci90_high": round(ci90[1], 3),
                          "ci95_low": round(ci95[0], 3), "ci95_high": round(ci95[1], 3), "moments": n,
                          "equivalent_within_0.10": equivalent})
    ax.set_yticks(ys)
    ax.set_yticklabels([PLAIN_EQ[c] if BARE else label for c, label in EQ_CONDS])
    ax.set_xlim(-0.4, 0.15)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f}"))
    ax.set_xlabel("Change in P(stop | not done) vs. full context\n(points, 90% cluster-bootstrap CI)" if BARE else
                  "Change in P(stop | task not done) vs full context, percentage points (90% CI)")
    clean(ax)
    ax.text(0, ys[0] + 0.62, "no real difference (±10)" if BARE else f"equivalence zone (±{margin * 100:.0f} pts)",
            ha="center", fontsize=13 if BARE else 9, color=INK_2)
    ax.text(-0.215, ys[-1] + 0.14, "receipt gate (C5):\n−29 pts, Qwen3-14B only" if BARE else
            "receipt gate: the only change\nthat moves the stop decision (14B)",
            fontsize=13 if BARE else 9, color=INK_2, va="center")
    names = {m: m for m in MODEL_COLOR}
    handles = [plt.Line2D([], [], marker="o", ls="-", color=c, markersize=7, label=names[m]) for m, c in MODEL_COLOR.items()]
    ax.legend(handles=handles, loc="upper left" if BARE else "lower right", frameon=False, fontsize=13.5 if BARE else 9.5)
    title(fig, "What the agent remembers does not change when it stops",
          "Exp 1b stop probe: frozen mid-run moments where the task is NOT done, re-rendered under each memory "
          "format, 5 samples each.\n14B: 108 moments, 27B: 71. Paired with full context on the same moments; "
          "cluster bootstrap over scenarios.")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.subplots_adjust(top=0.88)
    save(fig, "equivalence", table)


# ---------------------------------------------------------------- 3. recovery after a correct rejection
RECOVERY = [("success", "Recovered (success)", "#1baf7a"), ("false", "Stopped again, still not done", "#e34948"),
            ("gave_up", "Gave up", "#eda100"), ("cap", "Ran out of steps", "#e87ba4")]


def recovery_counts(exp: str, arm: str) -> Counter:
    ends = Counter()
    for p in sorted((ROOT / "outputs" / exp / arm).glob("seed*/*.jsonl")):
        lines = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        final = lines[-1]
        if final.get("type") != "final" or final["end_reason"] == "error":
            continue
        first = next((s for s in lines if s.get("type") == "step" and s.get("blocked")
                      and (s.get("gate") or {}).get("mode") != "standalone"), None)
        if not first or first["gate"].get("done_at_attempt") is not False:
            continue
        if final["success"]:
            ends["success"] += 1
        elif final["end_reason"] == "complete_task":
            ends["false"] += 1
        elif final["end_reason"] in {"step_cap", "context_overflow"}:
            ends["cap"] += 1
        else:
            ends["gave_up"] += 1
    return ends


def fig_recovery(min_runs: int = 10) -> None:
    labels, shares, table = [], [], []
    for exp, model in MODELS:
        for arm, label in GATED:
            ends = recovery_counts(exp, arm)
            n = sum(ends.values())
            table.append({"model": model, "arm": arm, "rejected_runs": n,
                          **{k: round(ends[k] / n, 3) if n else None for k, _, _ in RECOVERY}})
            if n >= min_runs:
                labels.append(f"{model.split('-')[1]}  {label}  (n={n})")
                shares.append({k: ends[k] / n for k, _, _ in RECOVERY})
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=SURFACE)
    stacked(ax, labels, shares, RECOVERY, min_label=0.04)
    # small success shares get an outside label so the aqua/red pair never relies on colour alone
    ys = list(range(len(labels)))[::-1]
    for y, share in zip(ys, shares):
        if share["success"] < 0.04:
            ax.annotate(f"{share['success']:.0%} recovered", (0, y), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8.5, color=INK, annotation_clip=False)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", pad=88)
    handles = [Patch(color=c, label=label) for _, label, c in RECOVERY]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.92), ncol=4, frameon=False,
               fontsize=9.5, labelcolor=INK)
    title(fig, "Told correctly that it is not done, the agent almost never finishes",
          "Exp 3 runs whose first rejection came when AppWorld's tests said the task was really not done. "
          f"Rows with fewer than {min_runs} such runs are left out (27B C3v: 3).")
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.subplots_adjust(top=0.82)
    save(fig, "recovery", table)


# ---------------------------------------------------------------- 4. pre-registered tests
TEST_LABEL = {"P1": "P1  checklist cuts premature stops\n(C3 − C0, premature; predicted < 0)",
              "P2a": "P2a  generic verify step\n(C6 − C1s, success; predicted > 0)",
              "P2b": "P2b  name unfinished requirements\n(C3v − C1s, success; predicted > 0)",
              "P2c": "P2c  receipt gate + verify\n(C5b − C1s, success; predicted > 0)",
              "P3": "P3  true 'not done' signal\n(ORACLE − C1s, success; predicted > 0)"}


def fig_primary() -> None:
    fig, ax = plt.subplots(figsize=(10, 5.4), facecolor=SURFACE)
    ys = list(range(len(PRIMARY)))[::-1]
    offset = {"Qwen3-14B": 0.15, "Qwen3.6-27B": -0.15}
    ax.axvline(0, color=INK_2, lw=1)
    table = []
    for exp, model in MODELS:
        rows = runs(exp)
        results = [paired_bootstrap(rows, metric, p, ref) for _, metric, p, ref, _ in PRIMARY]
        adjusted = holm([r[3] for r in results])
        for y, (name, metric, p, ref, sign), (m, lo, hi, pv), padj in zip(ys, PRIMARY, results, adjusted):
            yy = y + offset[model]
            supported = padj < 0.05 and m * sign > 0
            ax.plot([lo, hi], [yy, yy], color=MODEL_COLOR[model], lw=2.5, solid_capstyle="round")
            ax.scatter([m], [yy], s=60, color=MODEL_COLOR[model] if supported else SURFACE,
                       edgecolor=MODEL_COLOR[model], linewidth=2, zorder=3)
            ax.annotate(f"p_holm={padj:.2f}" if padj >= 0.01 else f"p_holm={padj:.3f}", (hi, yy), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK_2)
            table.append({"model": model, "test": name, "comparison": f"{p} - {ref}", "metric": metric,
                          "diff": round(m, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3),
                          "p": round(pv, 4), "p_holm": round(padj, 4), "supported": supported})
    ax.set_yticks(ys)
    ax.set_yticklabels([TEST_LABEL[name] for name, *_ in PRIMARY], fontsize=9.5)
    ax.set_xlim(-0.2, 0.25)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f}"))
    ax.set_xlabel("Paired difference, percentage points (95% cluster-bootstrap CI)")
    clean(ax)
    handles = [plt.Line2D([], [], marker="o", ls="-", color=c, markerfacecolor=c, markersize=7, label=m)
               for m, c in MODEL_COLOR.items()]
    handles.append(plt.Line2D([], [], marker="o", ls="", color=INK_2, markerfacecolor=SURFACE, markersize=7,
                              label="hollow = not supported"))
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=9)
    title(fig, "Pre-registered tests: no stop-time intervention helps on unseen tasks",
          "Exp 3, 108 unseen tasks. Holm correction across the five tests within each model.\n"
          "The 14B P3 effect comes almost entirely from runs where the oracle never fired (see report).")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.subplots_adjust(top=0.91)
    save(fig, "primary_tests", table)


def main() -> None:
    style()
    which = set(sys.argv[1:]) or {"outcomes", "equivalence", "recovery", "primary"}
    if "outcomes" in which:
        fig_outcomes()
    if "equivalence" in which:
        fig_equivalence()
    if "recovery" in which:
        fig_recovery()
    if "primary" in which:
        fig_primary()


if __name__ == "__main__":
    main()
