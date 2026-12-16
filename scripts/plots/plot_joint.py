"""Joint certificate (step 15, preserve.json): the deployed adapter's bound and the certified loss.

    python scripts/plots/plot_joint.py <trajectory dir> <out.png>

x: training-error cap tau of the rounding (fixed in advance; 'none' = no cap).
Top: B + D (bound on the deployed adapter's error), B (bound on the rounded adapter), Lamb et al.,
and the deployed adapter's held-out error. Bottom: certified loss D against the deployed adapter and
the actual held-out loss.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TR, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
DEP, ROUND, LAMBC = "#d6336c", "#6a4ce2", "#00b894"
RUNS = [("r2_n_4000", "LoRA-XS r = 2, n = 4,000"), ("r2_n_8000", "LoRA-XS r = 2, n = 8,000"),
        ("r4_n_4000", "LoRA-XS r = 4, n = 4,000"), ("r4_n_8000", "LoRA-XS r = 4, n = 8,000")]
LAMB = {"r2_n_4000": 0.702, "r2_n_8000": 0.535, "r4_n_4000": 0.771, "r4_n_8000": 0.611}
ORDER = [0.01, 0.02, 0.05, None]
LABELS = ["0.01", "0.02", "0.05", "none"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), sharey="row")
for j, (key, title) in enumerate(RUNS):
    p = json.load(open(f"{TR}/loraxs_{key}_e6_s_1/preserve.json"))
    by = {r["tau"]: r for r in p["results"]}
    rs = [by[t] for t in ORDER]
    x = list(range(len(ORDER)))
    m = str(p["m"])
    held_w = p["deployed"]["heldout_risk"]

    ax = axes[0, j]
    ax.axhspan(0.5, 1.0, color=SHADE, zorder=0)
    ax.axhline(LAMB[key], color=LAMBC, lw=1.6, ls=(0, (6, 2)), zorder=2)
    ax.axhline(held_w, color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), zorder=2)
    ax.plot(x, [r["B_plus_D"] for r in rs], color=DEP, lw=2.4, marker="o", ms=6, mec="white", zorder=4)
    ax.plot(x, [r["B"] for r in rs], color=ROUND, lw=1.8, ls=(0, (4, 2)), marker="o", ms=5,
            mfc="white", mec=ROUND, zorder=4)
    ax.set_ylim(0.1, 0.9)
    ax.set_title(title, loc="left", fontsize=11, color=INK)

    ax = axes[1, j]
    ax.plot(x, [r["D"][m]["D"] for r in rs], color=DEP, lw=2.4, marker="o", ms=6, mec="white", zorder=4)
    ax.plot(x, [r["heldout_loss_vs_deployed"] for r in rs], color=DEP, lw=1.8, ls=(0, (4, 2)),
            marker="o", ms=5, mfc="white", mec=DEP, zorder=4)
    ax.axhline(0, color=AXIS, lw=1, zorder=1)
    ax.set_ylim(-0.01, 0.3)
    ax.set_xlabel("Training-error cap τ")
    for ax in axes[:, j]:
        ax.set_xticks(x); ax.set_xticklabels(LABELS)
        ax.set_xlim(-0.3, len(ORDER) - 0.7)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
axes[0, 0].set_ylabel("Error bound", color=INK)
axes[1, 0].set_ylabel("Loss vs deployed adapter", color=INK)
h = [Line2D([], [], color=DEP, lw=2.4, marker="o", mec="white", label="Deployed adapter: B + D"),
     Line2D([], [], color=ROUND, lw=1.8, ls=(0, (4, 2)), marker="o", mfc="white", mec=ROUND,
            label="Rounded adapter: B"),
     Line2D([], [], color=LAMBC, lw=1.6, ls=(0, (6, 2)), label="Lamb et al. (their code)"),
     Line2D([], [], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), label="Deployed adapter, held-out error"),
     Line2D([], [], color=DEP, lw=2.4, marker="o", mec="white", label="Certified loss D (bottom)"),
     Line2D([], [], color=DEP, lw=1.8, ls=(0, (4, 2)), marker="o", mfc="white", mec=DEP,
            label="Actual held-out loss (bottom)")]
h = [h[0], h[1], h[2], h[3], h[5]]
h[0].set_label("Deployed adapter: B + D (top) / certified loss D (bottom)")
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.05, 1.0), ncol=3, frameon=False, fontsize=9.8,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig(OUT, dpi=160, facecolor="white")
