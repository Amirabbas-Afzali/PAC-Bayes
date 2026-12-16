"""Behavioural code: certified bound and held-out error against the number of directions actually used.

    python scripts/plots/plot_directions_used.py <trajectory dir> <out.png>

One point per number of non-zero directions: the best certificate (over metric power, resolution and
prior) that uses exactly that many. Lines are local-linear (LOWESS) fits in log x. Shading = bound minus
held-out error.
"""
import json
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TR, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PURPLE = "#6a4ce2"
RUNS = [("r2_n_4000", "LoRA-XS r = 2, n = 4,000"), ("r2_n_8000", "LoRA-XS r = 2, n = 8,000"),
        ("r4_n_4000", "LoRA-XS r = 4, n = 4,000"), ("r4_n_8000", "LoRA-XS r = 4, n = 8,000")]


def lowess(x, y, xs, frac=0.45):
    """Local-linear fit with tricube weights over the nearest frac of the points."""
    m = max(4, int(np.ceil(frac * len(x))))
    out = []
    for x0 in xs:
        d = np.abs(x - x0)
        h = np.sort(d)[m - 1] + 1e-12
        w = np.clip(1 - (d / h) ** 3, 0, None) ** 3
        A = np.stack([np.ones_like(x), x - x0], 1) * np.sqrt(w)[:, None]
        beta = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]
        out.append(beta[0])
    return np.array(out)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
for ax, (key, title) in zip(axes, RUNS):
    p = json.load(open(f"{TR}/loraxs_{key}_e6_s_1/whitened_v2.json"))
    rows = [r for r in p["rows"] if r["kind"] == "whitened"]
    full = [r for r in p["rows"] if r["kind"] == "unquantised"][0]
    best = {}
    for r in rows:
        nz = r["code"]["nonzero"]
        if nz >= 1 and (nz not in best or r["bound"] < best[nz]["bound"]):
            best[nz] = r
    nz = np.array(sorted(best))
    bd = np.array([best[k]["bound"] for k in nz])
    ho = np.array([best[k]["heldout_risk"] for k in nz])
    lx = np.log(nz)
    xs = np.exp(np.linspace(lx.min(), lx.max(), 200))
    fb, fh = lowess(lx, bd, np.log(xs)), lowess(lx, ho, np.log(xs))
    ax.fill_between(xs, fh, fb, color=PURPLE, alpha=0.08, lw=0, zorder=1)
    ax.scatter(nz, bd, s=16, color=PURPLE, alpha=0.45, lw=0, zorder=3)
    ax.scatter(nz, ho, s=16, facecolor="white", edgecolor=PURPLE, alpha=0.6, lw=0.9, zorder=3)
    ax.plot(xs, fb, color=PURPLE, lw=2.4, zorder=4)
    ax.plot(xs, fh, color=PURPLE, lw=1.8, ls=(0, (4, 2)), zorder=4)
    ax.axhline(full["heldout_risk"], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), zorder=2)
    ax.axhline(p["pi_ref"]["heldout_risk"], color=INK, lw=1.2, ls=(0, (5, 3)), zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1000)
    ax.set_ylim(0, 0.8)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Directions used")
axes[0].set_ylabel("Error / bound", color=INK)
h = [Line2D([], [], color=PURPLE, lw=2.4, marker="o", ms=4, mec="none", label="Certified bound (kl⁻¹)"),
     Line2D([], [], color=PURPLE, lw=1.8, ls=(0, (4, 2)), marker="o", ms=4, mfc="white", mec=PURPLE,
            label="Held-out error"),
     Patch(color=PURPLE, alpha=0.15, label="Bound − held-out"),
     Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 3)), label="π_ref, held-out error"),
     Line2D([], [], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), label="Unprojected adapter, held-out error")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.05, 1.0), ncol=5, frameon=False, fontsize=9.8,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT, dpi=160, facecolor="white")
