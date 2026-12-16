"""Best certificate per setting and method, with held-out error of the certified adapter.

    python scripts/plots/plot_final_bars.py <trajectory dir> <out.png>
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from preference.occam import occam_bound  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TR, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
RUNS = [("r2_n_4000", "r = 2\nn = 4,000"), ("r2_n_8000", "r = 2\nn = 8,000"),
        ("r4_n_4000", "r = 4\nn = 4,000"), ("r4_n_8000", "r = 4\nn = 8,000")]
LAMB_XS = {"r2_n_4000": 0.702, "r2_n_8000": 0.535, "r4_n_4000": 0.771, "r4_n_8000": 0.611}
LAMB_GT = {"4000": 0.434, "8000": 0.378}  # Lamb's best LoRA-GT certificate (Catoni) at that n
METHODS = [("lamb_xs", "Lamb et al., LoRA-XS", "#c2c2c2"),
           ("v2", "Behavioural code (full search)", "#6a4ce2"),
           ("est", "Behavioural code (estimated pick)", "#eb6834"),
           ("tau", "Behavioural code (estimated pick, τ = 0.05)", "#f2a541")]
TAU = 0.05


def best_v2(path):
    rows = [r for r in json.load(open(path))["rows"] if r["kind"] == "whitened"]
    b = min(rows, key=lambda r: r["bound"])
    return b["bound"], b["heldout_risk"]


vals = {}
for key, _ in RUNS:
    base = f"{TR}/loraxs_{key}_e6_s_1"
    pr = [r for r in json.load(open(base + "/projection.json"))["rows"] if r["kind"] == "fisher_sqrt"]
    pb = min(pr, key=lambda r: r["bounds"]["iso"])
    vals[key] = {"lamb_xs": (LAMB_XS[key], None), "lamb_gt": (LAMB_GT[key.split("_n_")[1]], None),
                 "proj": (pb["bounds"]["iso"], pb["heldout_risk"]),
                 "v2": best_v2(base + "/whitened_v2.json")}
    c = json.load(open(base + "/select.json"))["certificate"]
    vals[key]["est"] = (c["bound"], c["heldout_risk"])
    pv = json.load(open(base + "/preserve.json"))
    t = [r for r in pv["results"] if r["tau"] == TAU][0]  # bound at the full delta (one statement)
    vals[key]["tau"] = (occam_bound(t["train_risk"], pv["n"], t["code"], 0.05), t["heldout_risk"])
    vals[key]["deployed"] = pv["deployed"]["heldout_risk"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(12, 5.6))
ax.axhspan(0.5, 0.85, color=SHADE, zorder=0)
w = 0.16
for g, (key, lab) in enumerate(RUNS):
    for m, (mk, _, col) in enumerate(METHODS):
        x = g + (m - (len(METHODS) - 1) / 2) * w
        b, h = vals[key][mk]
        ax.bar(x, b, w * 0.9, color=col, zorder=3)
        ax.text(x, b + 0.008, f"{b:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        if h is not None:
            ax.plot([x - w * 0.4, x + w * 0.4], [h, h], color=INK, lw=2.2, zorder=5)
    x0, x1 = g - len(METHODS) / 2 * w, g + len(METHODS) / 2 * w
    ax.plot([x0, x1], [vals[key]["deployed"]] * 2, color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), zorder=6)
ax.set_xticks(range(len(RUNS))); ax.set_xticklabels([l for _, l in RUNS], color=INK)
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 0.85)
ax.set_ylabel("Certified bound", color=INK)
ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
h = [Patch(color=c, label=l) for _, l, c in METHODS]
h.append(Line2D([], [], color=INK, lw=2.2, label="Held-out error of the certified adapter"))
h.append(Line2D([], [], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), label="Held-out error of the trained adapter"))
ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0, 1.16), ncol=3, frameon=False, fontsize=9.5,
          labelcolor=INK)
fig.tight_layout()
fig.savefig(OUT, dpi=160, facecolor="white")
print("ok")
