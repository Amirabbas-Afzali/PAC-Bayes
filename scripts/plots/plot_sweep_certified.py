"""n-sweep: the tau = 0.05 rounded adapter's bound, without (delta = 0.05) and with a certified loss
(B at delta/2, the other delta/2 for D on 2,000 fresh unlabelled prompts).

    python scripts/plots/plot_sweep_certified.py <model dir> <out.png>
"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, "src")
from preference.occam import occam_bound  # noqa: E402

ROOT, OUT = sys.argv[1], sys.argv[2]
RS = (2, 4)
NS = (1000, 2000, 3000, 4000, 8000, 12000, 16000, 20000, 24984)
SEEDS = (1, 2, 3)
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
LINES = [("plain", "Behavioural code (τ = 0.05)", "#f2a541", "-"),
         ("cert", "Behavioural code (τ = 0.05), with certified loss (2,000 unlabelled prompts)", "#a55f12",
          (0, (5, 2)))]


def value(r, n, s, kind):
    try:
        p = json.load(open(f"{ROOT}/sweep/loraxs_r{r}_n_{n}_e6_s_{s}/preserve.json"))
    except FileNotFoundError:
        return None
    t = [x for x in p["results"] if x["tau"] == 0.05]
    if not t:
        return None
    t = t[0]
    return occam_bound(t["train_risk"], p["n"], t["code"], 0.05) if kind == "plain" else t["B"]


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, len(RS), figsize=(11.8, 4.7), sharey=True)
x = np.array(NS)
for j, r in enumerate(RS):
    ax = axes[j]
    ax.axhspan(0.5, 1.05, color=SHADE, zorder=0)
    for kind, _, col, ls in LINES:
        st = []
        for n in NS:
            v = [y for y in (value(r, n, s, kind) for s in SEEDS) if y is not None]
            st.append((np.mean(v), min(v), max(v)) if v else (np.nan,) * 3)
        st = np.array(st)
        ok = ~np.isnan(st[:, 0])
        ax.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.15, lw=0, zorder=2)
        ax.plot(x[ok], st[ok, 0], color=col, lw=2.2, ls=ls, marker="o", ms=4, mec="white", zorder=3)
    ax.set_ylim(0.2, 0.8)
    ax.set_title(f"LoRA-XS r = {r}", loc="left", fontsize=11.5, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(NS)
    ax.set_xticklabels(["1k", "2k", "3k", "4k", "8k", "12k", "16k", "20k", "25k"], fontsize=8.5)
    ax.minorticks_off()
    ax.set_xlabel("Training examples n")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Certified bound", color=INK)
h = [Line2D([], [], color=c, lw=2.2, ls=ls, marker="o", ms=4, mec="white", label=l) for _, l, c, ls in LINES]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=1, frameon=False, fontsize=10,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(OUT, dpi=160, facecolor="white")
