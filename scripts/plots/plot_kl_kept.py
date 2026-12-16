"""Share of the fine-tuned adapter's KL from pi_ref, and of its training-error gain, kept by projection.

    python scripts/plots/plot_kl_kept.py <trajectory dir> <out.png>
"""
import glob
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TR, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C = {"fisher_sqrt": "#0f4a96", "random_uniform": "#f47230"}
LAB = {"fisher_sqrt": "Top-k Fisher directions", "random_uniform": "Random k-dim subspace"}
RUNS = [("loraxs_r2_n_4000_e6", "LoRA-XS r = 2, n = 4,000"), ("loraxs_r2_n_8000_e6", "LoRA-XS r = 2, n = 8,000"),
        ("loraxs_r4_n_4000_e6", "LoRA-XS r = 4, n = 4,000"), ("loraxs_r4_n_8000_e6", "LoRA-XS r = 4, n = 8,000")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
for ax, (key, title) in zip(axes, RUNS):
    p = json.load(open(glob.glob(f"{TR}/{key}*/projection.json")[0]))
    full = [r for r in p["rows"] if r["kind"] == "full"][0]
    e_ref, e_full = p["pi_ref"]["train_risk"], full["train_risk"]
    ks = p["ks"]
    for kind, col in C.items():
        rows = [[r for r in p["rows"] if r["kind"] == kind and r["k"] == k][0] for k in ks]
        kl = [r["kl_true"] / full["kl_true"] for r in rows]
        gain = [(e_ref - r["train_risk"]) / (e_ref - e_full) for r in rows]
        ax.plot(ks, kl, color=col, lw=2.2, marker="o", ms=5, mec="white", mew=1, zorder=4)
        ax.plot(ks, gain, color=col, lw=1.6, ls=(0, (4, 2)), marker="o", ms=4, mfc="white", mec=col,
                mew=1.2, zorder=4)
    ax.axhline(1, color=AXIS, lw=1, zorder=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks], fontsize=8.5)
    ax.minorticks_off()
    ax.set_ylim(-0.1, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("k: directions kept")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Share of the full adapter's value", color=INK)
h = [Line2D([], [], color=C[k], lw=2.2, marker="o", mec="white", label=LAB[k]) for k in C]
h += [Line2D([], [], color=INK2, lw=2.2, marker="o", mec="white", label="KL from π_ref kept"),
      Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), marker="o", mfc="white", mec=INK2,
             label="Training-error gain kept")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.045, 1.0), ncol=4, frameon=False, fontsize=10,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT, dpi=160, facecolor="white")
print("ok")
