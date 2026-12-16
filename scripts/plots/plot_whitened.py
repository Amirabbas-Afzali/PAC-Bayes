"""Whitened (behavioural) coding vs the Fisher-projection and random frames, n = 4,000 / 8,000.

    python scripts/plots/plot_whitened.py <trajectory dir> <out.png>

Top: training (solid) and held-out (dashed) error of the certified adapter against k.
Bottom: certified bound (solid) and held-out error (dashed). For the whitened code, each k shows
the resolution s with the best bound (the certificate pays for the whole (k, s) menu).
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
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
C = {"white": "#6a4ce2", "fisher_sqrt": "#0f4a96", "random_uniform": "#f47230"}
LAB = {"white": "Whitened (behavioural) code", "fisher_sqrt": "Top-k Fisher directions, Fisher-scaled steps",
       "random_uniform": "Random k-dim subspace"}
RUNS = [("loraxs_r2_n_4000_e6", "LoRA-XS r = 2, n = 4,000"), ("loraxs_r2_n_8000_e6", "LoRA-XS r = 2, n = 8,000"),
        ("loraxs_r4_n_4000_e6", "LoRA-XS r = 4, n = 4,000"), ("loraxs_r4_n_8000_e6", "LoRA-XS r = 4, n = 8,000")]
LAMB = {"loraxs_r2_n_4000_e6": 0.702, "loraxs_r2_n_8000_e6": 0.535,
        "loraxs_r4_n_4000_e6": 0.771, "loraxs_r4_n_8000_e6": 0.611}


def series(key):
    d = glob.glob(f"{TR}/{key}*")[0]
    pw = json.load(open(d + "/whitened.json"))
    pp = json.load(open(d + "/projection.json"))
    out = {}
    rows = [r for r in pw["rows"] if r["kind"] == "whitened"]
    best = [min([r for r in rows if r["k"] == k], key=lambda r: r["bound"]) for k in pw["ks"]]
    out["white"] = (pw["ks"], [r["train_risk"] for r in best], [r["heldout_risk"] for r in best],
                    [r["bound"] for r in best])
    for kind in ("fisher_sqrt", "random_uniform"):
        rr = [[r for r in pp["rows"] if r["kind"] == kind and r["k"] == k][0] for k in pp["ks"]]
        out[kind] = (pp["ks"], [r["train_risk"] for r in rr], [r["heldout_risk"] for r in rr],
                     [r["bounds"]["iso"] for r in rr])
    full = [r for r in pp["rows"] if r["kind"] == "full"][0]
    return out, pp["pi_ref"]["train_risk"], full, pp["ks"]


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), sharey="row")
for j, (key, title) in enumerate(RUNS):
    s, ref_train, full, ks_all = series(key)
    for i in (0, 1):
        ax = axes[i, j]
        if i == 1:
            ax.axhspan(0.5, 1.02, color=SHADE, zorder=0)
        for kind, col in C.items():
            if i == 1 and kind == "random_uniform":
                continue
            ks, tr, ho, bd = s[kind]
            ax.plot(ks, tr if i == 0 else bd, color=col, lw=2.2, marker="o", ms=5, mec="white", mew=1, zorder=4)
            ax.plot(ks, ho, color=col, lw=1.6, ls=(0, (4, 2)), marker="o", ms=4, mfc="white", mec=col,
                    mew=1.2, zorder=4)
        if i == 0:
            ax.axhline(ref_train, color=INK, lw=1.2, ls=(0, (5, 3)), zorder=2)
            ax.axhline(full["train_risk"], color=INK2, lw=1.2, ls=(0, (1, 2)), zorder=2)
        else:
            ax.axhline(full["bounds"]["iso"], color=INK2, lw=1.2, ls=(0, (1, 2)), zorder=2)
            ax.axhline(full["heldout_risk"], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), zorder=2)
            ax.axhline(LAMB[key], color="#00b894", lw=1.6, ls=(0, (6, 2)), zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks_all); ax.set_xticklabels([str(k) for k in ks_all], fontsize=8.5)
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_title(title, loc="left", fontsize=11, color=INK)
        else:
            ax.set_xlabel("k: directions kept")
axes[0, 0].set_ylabel("Error of the certified adapter", color=INK)
axes[1, 0].set_ylabel("Certified bound (kl⁻¹)", color=INK)
h = [Line2D([], [], color=C[k], lw=2.2, marker="o", mec="white", label=LAB[k]) for k in C]
h += [Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 3)), label="π_ref (top row)"),
      Line2D([], [], color=INK2, lw=1.2, ls=(0, (1, 2)), label="Unprojected adapter"),
      Line2D([], [], color="#00b894", lw=1.6, ls=(0, (6, 2)), label="Lamb et al. (their code)"),
      Line2D([], [], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), label="Unprojected adapter, held-out error"),
      Line2D([], [], color=INK2, lw=2.2, marker="o", mec="white", label="Training error (top) / bound (bottom)"),
      Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), marker="o", mfc="white", mec=INK2,
             label="Held-out error")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.05, 1.0), ncol=4, frameon=False, fontsize=9.8,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT, dpi=160, facecolor="white")
print("ok")
