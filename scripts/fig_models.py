"""Poster figure: success and premature-stop rate per strategy, Qwen3-14B vs Qwen3.6-27B (Exp 3).

    uv run --no-project --with matplotlib python scripts/fig_models.py
Writes figures/models_by_strategy.png (+ .pdf) and figures/models_by_strategy.csv (table view).
Crashed runs (end_reason "error") and unfinished logs are left out, so this is safe to run on partial data.
"""

from __future__ import annotations

import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
import os  # noqa: E402
BARE = os.environ.get("BARE") == "1"  # poster version: no title or caption, bigger text, figures/poster/
sys.path.insert(0, str(ROOT))
from src.metrics import load_run  # noqa: E402

MODELS = [("exp3", "Qwen3-14B"), ("exp3_q36", "Qwen3.6-27B")]
COLORS = {"Qwen3-14B": "#2a78d6", "Qwen3.6-27B": "#eb6834"}  # categorical slots 1-2 (reference palette)
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ARMS = [  # (policy, label), grouped: memory baselines | verify-at-stop arms | upper bound
    ("C0", "C0  full context"), ("C1", "C1  masking"), ("C3", "C3  checklist"),
    ("C1s", "C1s  standalone stop"), ("C6", "C6  verify nudge"), ("C3v", "C3v  checklist + verify"),
    ("C5b", "C5b  receipts + verify"), ("ORACLE", "ORACLE  true 'not done' signal"),
]
METRICS = [("success", "Success rate"), ("premature", "Premature-stop rate")]


def cluster_ci(rows: list[dict], key: str, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    by = defaultdict(list)
    for r in rows:
        by[r["scenario"]].append(r[key])
    scen, rng, means = list(by), random.Random(seed), []
    for _ in range(n):
        pick = [x for s in (rng.choice(scen) for _ in scen) for x in by[s]]
        means.append(sum(pick) / len(pick))
    means.sort()
    flat = [x for s in scen for x in by[s]]
    return sum(flat) / len(flat), means[int(0.025 * n)], means[int(0.975 * n)]


def safe_load(path: Path) -> dict | None:
    try:
        return load_run(path)
    except (ValueError, KeyError):  # half-downloaded or still-running log
        return None


def main() -> None:
    stats, table = {}, []
    for exp, model in MODELS:
        rows = [r for p in sorted((ROOT / "outputs" / exp).glob("*/seed*/*.jsonl")) if (r := safe_load(p))]
        rows = [r for r in rows if not r["error"]]
        for policy, _ in ARMS:
            sub = [r for r in rows if r["policy"] == policy]
            for key, _ in METRICS:
                m, lo, hi = cluster_ci(sub, key)
                stats[(model, policy, key)] = (m, lo, hi)
                table.append({"model": model, "strategy": policy, "metric": key, "mean": round(m, 3),
                              "ci_low": round(lo, 3), "ci_high": round(hi, 3), "runs": len(sub)})

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13 if BARE else 11, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, facecolor=SURFACE)
    ys = list(range(len(ARMS)))[::-1]
    offset = {"Qwen3-14B": -0.13, "Qwen3.6-27B": 0.13}
    for ax, (key, title) in zip(axes, METRICS):
        ax.set_facecolor(SURFACE)
        for y in (4.5, 0.5):  # group dividers
            ax.axhline(y, color=GRID, lw=1, zorder=0)
        for y, (policy, _) in zip(ys, ARMS):
            a, b = stats[("Qwen3-14B", policy, key)][0], stats[("Qwen3.6-27B", policy, key)][0]
            ax.plot([a, b], [y, y], color=GRID, lw=2, zorder=1, solid_capstyle="round")  # dumbbell bar
            for model in COLORS:
                m, lo, hi = stats[(model, policy, key)]
                yy = y + offset[model]
                ax.plot([lo, hi], [yy, yy], color=COLORS[model], lw=2, alpha=0.55, solid_capstyle="round", zorder=2)
                ax.scatter([m], [yy], s=70, color=COLORS[model], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.set_title(title, loc="left", color=INK, fontsize=12, pad=10)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        # direct labels on the first row only (two series)
        for model in COLORS:
            m = stats[(model, ARMS[0][0], key)][0]
            ax.annotate(model, (m, ys[0] + offset[model]), xytext=(0, 9 if offset[model] > 0 else -15),
                        textcoords="offset points", ha="center", fontsize=9, color=INK_2)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([label for _, label in ARMS])
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=8, label=m) for m, c in COLORS.items()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 1.0), ncol=2, frameon=False, fontsize=10, labelcolor=INK)
    if not BARE:
        fig.suptitle("The bigger model wins under every strategy; the strategy itself barely matters",
                 x=0.01, y=0.995, ha="left", va="top", color=INK, fontsize=14, fontweight="bold")
    if not BARE:
        fig.text(0.01, 0.005, "108 unseen AppWorld test tasks; 14B: 3 seeds, 27B: 2 seeds. Dots = mean, lines = 95% "
             "cluster-bootstrap CI over scenarios.\nPremature stop = agent claimed done while a required change was missing. "
             "Full matrix: every run finished.", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.subplots_adjust(top=0.86)

    out = ROOT / "figures" / ("poster" if BARE else "")
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"models_by_strategy.{ext}", dpi=300, facecolor=SURFACE,
                    **({"bbox_inches": "tight", "pad_inches": 0.08} if BARE else {}))
    with (out / "models_by_strategy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for (model, policy, key), (m, lo, hi) in stats.items():
        if key == "success":
            print(f"{model:<12} {policy:<7} success {m:.3f} [{lo:.3f}, {hi:.3f}]  "
                  f"premature {stats[(model, policy, 'premature')][0]:.3f}")


if __name__ == "__main__":
    main()
