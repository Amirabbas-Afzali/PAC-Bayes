"""Projection certificates: training error and bound vs k, Fisher frames vs random frames.

    PYTHONPATH=src python scripts/plots/plot_projection.py <trajectory dir> <out.png>
"""
import glob
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from preference.occam import occam_bound
from preference.projection import code_lengths, fisher_eig, frame

TR, OUT = sys.argv[1], sys.argv[2]
LARGE = len(sys.argv) > 3 and sys.argv[3] == "large"
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
C = {"fisher_scaled": "#0f4a96", "fisher_sqrt": "#257de0", "fisher_uniform": "#84b9f3", "random_uniform": "#f47230"}
LAB = {"fisher_scaled": "Top-k Fisher directions, Fisher-scaled steps",
       "fisher_sqrt": "Top-k Fisher directions, √-scaled steps",
       "fisher_uniform": "Top-k Fisher directions, equal steps",
       "random_uniform": "Random k-dim subspace"}
ORDER = [("loraxs_r4_n_500", "LoRA-XS r = 4, n = 500"), ("loraxs_r4_n_1000", "LoRA-XS r = 4, n = 1,000"),
         ("loraxs_r2_n_1000", "LoRA-XS r = 2, n = 1,000"), ("tinylora_u4", "LoRA-GT u = 4, n = 500")]
if LARGE:  # show the (phi_1/phi_i)^(1/4) shape as "Fisher-scaled"; drop the (.)^(1/2) one
    del C["fisher_scaled"]
    C["fisher_sqrt"] = "#0f4a96"
    LAB["fisher_sqrt"] = "Top-k Fisher directions, Fisher-scaled steps"
    ORDER = [("loraxs_r2_n_4000_e6", "LoRA-XS r = 2, n = 4,000"), ("loraxs_r2_n_8000_e6", "LoRA-XS r = 2, n = 8,000"),
             ("loraxs_r4_n_4000_e6", "LoRA-XS r = 4, n = 4,000"), ("loraxs_r4_n_8000_e6", "LoRA-XS r = 4, n = 8,000")]
# Lamb's certificate (his code, kl^-1, best bit width) for the same rank and n, from his pipeline
LAMB = {"loraxs_r2_n_4000_e6": 0.702, "loraxs_r2_n_8000_e6": 0.535,
        "loraxs_r4_n_4000_e6": 0.771, "loraxs_r4_n_8000_e6": 0.611}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), sharey="row")
for j, (key, title) in enumerate(ORDER):
    d = glob.glob(f"{TR}/{key}*")[0]
    p = json.load(open(f"{d}/projection.json"))
    t = json.load(open(f"{d}/trajectory.json"))
    ep = p["epochs"][0]  # the best-held-out epoch
    rows = [r for r in p["rows"] if r["epoch"] == ep]
    full = [r for r in rows if r["kind"] == "full"][0]
    F = np.load(t["fisher_dir"].replace("experiments/", "results/isambard/experiments/", 1) + "/fisher.npz")["F"]
    phi, V = fisher_eig(F)
    B, g = frame("fisher_scaled", 4, phi, V)
    ref_code = code_lengths(np.zeros(4, int), g, B.T @ F @ B, 4, p["menu_size"], 1)["iso"]
    ref_bound = occam_bound(p["pi_ref"]["train_risk"], p["n"], ref_code, 0.05)
    ks = p["ks"]
    for i, metric in enumerate(("train_risk", "bound")):
        ax = axes[i, j]
        if metric == "bound":
            ax.axhspan(0.5, 1.02, color=SHADE, zorder=0)
        for kind in C:
            if not any(r["kind"] == kind for r in rows):
                continue
            if LARGE and metric == "bound" and kind != "fisher_sqrt":  # bottom row: Fisher-scaled only
                continue
            ys = []
            for k in ks:
                rr = [r for r in rows if r["kind"] == kind and r["k"] == k]
                ys.append(np.mean([r[metric] if metric == "train_risk" else r["bounds"]["iso"] for r in rr]))
            ax.plot(ks, ys, color=C[kind], lw=2.2, marker="o", ms=5, mec="white", mew=1, zorder=4)
            if LARGE:  # held-out error of the same projected adapters (both rows: in the bottom row it shows tightness)
                hs = [np.mean([r["heldout_risk"] for r in rows if r["kind"] == kind and r["k"] == k]) for k in ks]
                ax.plot(ks, hs, color=C[kind], lw=1.6, ls=(0, (4, 2)), marker="o", ms=4, mfc="white",
                        mec=C[kind], mew=1.2, zorder=4)
        ref = p["pi_ref"]["train_risk"] if metric == "train_risk" else ref_bound
        fl = full["train_risk"] if metric == "train_risk" else full["bounds"]["iso"]
        if not (LARGE and metric == "bound"):  # no pi_ref line in the large-n bound row
            ax.axhline(ref, color=INK, lw=1.2, ls=(0, (5, 3)), zorder=2)
        ax.axhline(fl, color=INK2, lw=1.2, ls=(0, (1, 2)), zorder=2)
        if metric == "bound" and LARGE:  # held-out error of the unprojected adapter, same 2,000 examples
            ax.axhline(full["heldout_risk"], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), zorder=2)
        if metric == "bound" and key in LAMB:
            ax.axhline(LAMB[key], color="#00b894", lw=1.6, ls=(0, (6, 2)), zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks], fontsize=8.5)
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_title(title if LARGE else f"{title}  (u = {p['u']}, epoch {ep:.0f})", loc="left", fontsize=11, color=INK)
        else:
            ax.set_xlabel("k: directions kept")
axes[0, 0].set_ylabel("Error of the projected adapter", color=INK)
axes[1, 0].set_ylabel("Certified bound (kl⁻¹, isotropic code)", color=INK)
h = [Line2D([], [], color=C[k], lw=2.2, marker="o", mec="white", label=LAB[k]) for k in C
     if LARGE or k != "fisher_sqrt"]
C_ORDER = list(C)
h += [Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 3)), label="π_ref (zero-shot), same menu"),
      Line2D([], [], color=INK2, lw=1.2, ls=(0, (1, 2)), label="Unprojected adapter")]
if LARGE:
    h.append(Line2D([], [], color="#00b894", lw=1.6, ls=(0, (6, 2)), label="Lamb et al. (their code)"))
    h.append(Line2D([], [], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), label="Unprojected adapter, held-out error"))
    h[len(C)] = Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 3)), label="π_ref (top row)")
    h += [Line2D([], [], color=INK2, lw=2.2, marker="o", mec="white", label="Training error (top) / bound (bottom)"),
          Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), marker="o", mfc="white", mec=INK2,
                 label="Held-out error")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.05, 1.0), ncol=4 if LARGE else 3, frameon=False, fontsize=9.8,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(OUT, dpi=160, facecolor="white")
print("ok")
