"""Predicted (estimated) vs exhaustive (searched) behavioural-code menu, per run.

    python scripts/plots/plot_select.py <trajectory dir> <out.png>

Top: training error of every menu entry, exact (searched) and predicted from one gradient pass
(estimated), joined by a segment. Bottom: the same for the bound; horizontal lines: the searched best
bound and the exact bound of the estimate's pick.
"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TR, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEARCH, EST = "#6a4ce2", "#eb6834"


def lowess(x, y, xs, frac=0.45):
    """Local-linear fit with tricube weights over the nearest frac of the points (as in
    plot_directions_used.py)."""
    m = max(4, int(np.ceil(frac * len(x))))
    out = []
    for x0 in xs:
        d = np.abs(x - x0)
        h = np.sort(d)[m - 1] + 1e-12
        w = np.clip(1 - (d / h) ** 3, 0, None) ** 3
        A = np.stack([np.ones_like(x), x - x0], 1) * np.sqrt(w)[:, None]
        out.append(np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0][0])
    return np.array(out)


RUNS = [("r2_n_4000", "LoRA-XS r = 2, n = 4,000"), ("r2_n_8000", "LoRA-XS r = 2, n = 8,000"),
        ("r4_n_4000", "LoRA-XS r = 4, n = 4,000"), ("r4_n_8000", "LoRA-XS r = 4, n = 8,000")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), sharey="row")
for j, (key, title) in enumerate(RUNS):
    d = f"{TR}/loraxs_{key}_e6_s_1"
    sel = json.load(open(f"{d}/select.json"))
    full = {(r["gamma"], round(r["s"], 10)): r for r in json.load(open(f"{d}/whitened_v2.json"))["rows"]
            if r["kind"] == "whitened"}
    pairs = [(p, full[(p["gamma"], round(p["s"], 10))]) for p in sel["rows"]
             if (p["gamma"], round(p["s"], 10)) in full and p["nonzero"] >= 1]
    x = np.array([p["nonzero"] for p, _ in pairs], float)
    for i, (pk, ek) in enumerate((("pred_train", "train_risk"), ("pred_bound", "bound"))):
        ax = axes[i, j]
        yp = np.array([p[pk] for p, _ in pairs])
        ye = np.array([e[ek] for _, e in pairs])
        ax.vlines(x, np.minimum(yp, ye), np.maximum(yp, ye), color=INK2, lw=0.8, alpha=0.5, zorder=2)
        ax.scatter(x, ye, s=22, color=SEARCH, lw=0, zorder=3)
        ax.scatter(x, yp, s=22, facecolor="white", edgecolor=EST, lw=1.2, zorder=4)
        lx = np.log(x)
        xs = np.exp(np.linspace(lx.min(), lx.max(), 200))
        ax.plot(xs, lowess(lx, ye, np.log(xs)), color=SEARCH, lw=2.4, zorder=5)
        ax.plot(xs, lowess(lx, yp, np.log(xs)), color=EST, lw=2.2, ls=(0, (4, 2)), zorder=5)
        if i == 1:
            best = min(e["bound"] for _, e in pairs)
            ax.axhline(best, color=SEARCH, lw=1.3, zorder=1)
            ax.axhline(sel["certificate"]["bound"], color=EST, lw=1.6, ls=(0, (5, 3)), zorder=1.5)
            ax.set_xlabel("Directions used")
            ax.set_ylim(0.3, 0.8)
        else:
            ax.set_title(title, loc="left", fontsize=11, color=INK)
            ax.set_ylim(0.1, 0.6)
        ax.set_xscale("log")
        ax.set_xlim(0.8, 1500)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
axes[0, 0].set_ylabel("Training error", color=INK)
axes[1, 0].set_ylabel("Certified bound (kl⁻¹)", color=INK)
h = [Line2D([], [], color=SEARCH, lw=2.4, marker="o", ms=6, label="Searched (exact)"),
     Line2D([], [], color=EST, lw=2.2, ls=(0, (4, 2)), marker="o", ms=6, mfc="white", mew=1.2,
            label="Estimated (one gradient pass)"),
     Line2D([], [], color=SEARCH, lw=1.3, label="Best bound, full search"),
     Line2D([], [], color=EST, lw=1.5, ls=(0, (5, 3)), label="Bound of the estimate's pick")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.05, 1.0), ncol=4, frameon=False, fontsize=9.8,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT, dpi=160, facecolor="white")
