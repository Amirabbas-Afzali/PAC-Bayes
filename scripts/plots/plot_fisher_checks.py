"""Reference Fisher: 1/2 w^T F w vs true KL on trained LoRA-GT adapters, and the Fisher spectra.

    python scripts/plots/plot_fisher_checks.py <experiments/Aegis... dir> <out.png>
"""
import glob
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

ROOT, OUT = sys.argv[1], sys.argv[2]
JUDGES = [("Llama-Guard-3-1B", "Llama Guard 3 1B"), ("Qwen3Guard-Gen-0.6B", "Qwen3Guard-Gen 0.6B")]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
U_C = {1: "#84b9f3", 2: "#257de0", 4: "#0f4a96"}
FRAMES = [("tinylora_u1_svdr4_tied_s_1", "LoRA-GT u = 1", "#84b9f3", "-"),
          ("tinylora_u2_svdr4_tied_s_1", "LoRA-GT u = 2", "#257de0", "-"),
          ("tinylora_u4_svdr4_tied_s_1", "LoRA-GT u = 4", "#0f4a96", "-"),
          ("loraxs_r2_s_1", "LoRA-XS r = 2", "#f9a26f", "-"),
          ("loraxs_r4_s_1", "LoRA-XS r = 4", "#c4520f", "-")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def style(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


fig, axes = plt.subplots(2, 2, figsize=(12.5, 11))
lo, hi = 3e-3, 1.5
for j, (key, name) in enumerate(JUDGES):
    # scatter: 1/2 w^T F w vs true KL
    ax = axes[0, j]
    pts = []
    for d in sorted(glob.glob(f"{ROOT}/{key}/fisher/tinylora_u*")):
        u = int(d.split("tinylora_u")[1].split("_")[0])
        m = json.load(open(d + "/fisher_meta.json"))
        for a in m["checks"].get("adapters", {}).values():
            pts.append((u, a["half_wFw"], a["true_kl"]))
    pts = np.array(pts)
    ax.plot([lo, hi], [lo, hi], ls=(0, (4, 4)), lw=1.2, color="#9c9c9c", zorder=1)
    for u in (1, 2, 4):
        s = pts[pts[:, 0] == u]
        ax.scatter(s[:, 1], s[:, 2], s=46, color=U_C[u], edgecolor="white", linewidth=1.1, zorder=3,
                   label=f"u = {u}")
    rho = spearmanr(pts[:, 1], pts[:, 2])[0]
    r = pearsonr(np.log(pts[:, 1]), np.log(pts[:, 2]))[0]
    ax.text(0.97, 0.04, f"Spearman {rho:.2f}\nPearson (log) {r:.2f}\n{len(pts)} adapters",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_title(name, loc="left", fontsize=12, color=INK)
    ax.set_xlabel("½ wᵀF̂w (nats)")
    if j == 0:
        ax.set_ylabel("True KL(π_ref ‖ π_w) (nats)")
        ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK)
    style(ax)
    # spectra: cumulative share of the trace
    ax = axes[1, j]
    for fd, lab, col, ls in FRAMES:
        ev = np.load(f"{ROOT}/{key}/fisher/{fd}/fisher.npz")["F"]
        phi = np.clip(np.linalg.eigvalsh(ev)[::-1], 0, None)
        cum = np.cumsum(phi) / phi.sum()
        ax.plot(np.arange(1, len(cum) + 1), cum, color=col, lw=2.2, ls=ls, label=lab)
    ax.axhline(0.9, color="#9c9c9c", lw=1, ls=(0, (4, 4)), zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(1, 1792); ax.set_ylim(0, 1.01)
    ax.set_xlabel("Number of top eigenvalues k")
    if j == 0:
        ax.set_ylabel("Share of tr F̂ in the top k eigenvalues")
        ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK)
    style(ax)
fig.tight_layout(h_pad=3)
fig.savefig(OUT, dpi=160, facecolor="white")
print("ok")
