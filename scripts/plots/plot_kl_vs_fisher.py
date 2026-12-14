import json, glob, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

ROOT = sys.argv[1]  # results/isambard/experiments/Aegis-AI-Content-Safety-Dataset-2.0
OUT = sys.argv[2]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SHADE = {1: "#84b9f3", 2: "#257de0", 4: "#0f4a96"}  # ordinal blue ramp, steps 250/450/650

models = [("Llama-Guard-3-1B", "Llama Guard 3 1B"), ("Qwen3Guard-Gen-0.6B", "Qwen3Guard-Gen 0.6B")]
data, stats = {}, {}
for key, _ in models:
    pts = []
    for d in sorted(glob.glob(f"{ROOT}/{key}/fisher/tinylora_u*")):
        u = int(d.split("tinylora_u")[1].split("_")[0])
        m = json.load(open(d + "/fisher_meta.json"))
        for a in m["checks"].get("adapters", {}).values():
            pts.append((u, a["half_wFw"], a["true_kl"]))
    pts = np.array(pts)
    data[key] = pts
    rho = spearmanr(pts[:, 1], pts[:, 2])[0]
    r = pearsonr(np.log(pts[:, 1]), np.log(pts[:, 2]))[0]
    stats[key] = (rho, r, len(pts))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharex=True, sharey=True)
lo, hi = 3e-3, 1.2
for ax, (key, name) in zip(axes, models):
    pts = data[key]
    ax.plot([lo, hi], [lo, hi], ls=(0, (4, 4)), lw=1.2, color="#9c9c9c", zorder=1)
    ax.text(1.05, 0.62, "y = x", color=INK2, fontsize=9, ha="right", va="top")
    for u in (1, 2, 4):
        s = pts[pts[:, 0] == u]
        ax.scatter(s[:, 1], s[:, 2], s=46, color=SHADE[u], edgecolor="white", linewidth=1.2,
                   zorder=3, label=f"u = {u} per layer")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    rho, r, n = stats[key]
    ax.set_title(f"{name}\nSpearman {rho:.2f} · Pearson (log) {r:.2f} · {n} adapters",
                 loc="left", fontsize=11, color=INK)
    ax.set_xlabel("½ wᵀF̂w  (Fisher quadratic, nats, log scale)")
axes[0].set_ylabel("True mean KL(π_ref ‖ π_w), nats, log scale")
axes[0].legend(loc="upper left", frameon=False, labelcolor=INK, fontsize=9.5)
fig.suptitle("The Fisher quadratic ranks trained adapters by their behavioural divergence;"
             " tighter for Llama Guard", x=0.06, ha="left", fontsize=13, color=INK, y=0.995)
fig.text(0.06, 0.005, "Each point: one trained, quantised LoRA-GT adapter (Llama Guard n = 100–28,984, Qwen n = 500–28,984; 2, 3, 4 bits).\n"
         "True KL and F̂ computed on the same 64 unlabelled Aegis calibration prompts.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
fig.savefig(OUT, dpi=170, facecolor="white")
print({k: tuple(round(x, 3) if isinstance(x, float) else x for x in v) for k, v in stats.items()})
