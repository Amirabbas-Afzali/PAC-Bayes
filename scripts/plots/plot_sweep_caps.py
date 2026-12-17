"""n-sweep: the trained adapter's joint certificate B + D for caps tau = 0.01, 0.02, 0.05.

    python scripts/plots/plot_sweep_caps.py <model dir> <out.png>

Top: B (delta/2) + D (delta/2, 2,000 fresh prompts), with Lamb et al. for reference.
Bottom: disagreement rate of the rounded and trained adapters on the fresh prompts.
Mean over 3 seeds; bands: min to max.
"""
import glob
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT, OUT = sys.argv[1], sys.argv[2]
RS = (2, 4)
NS = (1000, 2000, 3000, 4000, 8000, 12000, 16000, 20000, 24984)
SEEDS = (1, 2, 3)
TAUS = [(0.01, "#e0a77a"), (0.02, "#b8732a"), (0.05, "#6b3410")]
INK, INK2, GRID, AXIS, SHADE, LAMBC = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3", "#9a9a9a"


def lamb(r, n, s):
    ss = f"_ss{s - 1}" if s > 1 else ""
    fs = glob.glob(f"{ROOT}/loraxs_r{r}_n_{n}{ss}_s_{s}/quantized_b_*/final_results.json")
    return min(json.load(open(f))["pac_bayes"]["bounds"]["Catoni"] for f in fs) if fs else None


def series(r, fn):
    out = []
    for n in NS:
        v = [x for x in (fn(r, n, s) for s in SEEDS) if x is not None]
        out.append((np.mean(v), min(v), max(v)) if v else (np.nan,) * 3)
    return np.array(out)


def joint(tau, key):
    def f(r, n, s):
        try:
            p = json.load(open(f"{ROOT}/sweep/loraxs_r{r}_n_{n}_e6_s_{s}/preserve.json"))
        except FileNotFoundError:
            return None
        t = [x for x in p["results"] if x["tau"] == tau]
        if not t:
            return None
        d = t[0]["D"][str(p["m"])]
        return t[0]["B"] + d["D"] if key == "bd" else d["disagreement"]
    return f


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, len(RS), figsize=(11.8, 8.0), sharex=True, sharey="row")
x = np.array(NS)
for j, r in enumerate(RS):
    ax = axes[0, j]
    ax.axhspan(0.5, 1.05, color=SHADE, zorder=0)
    st = series(r, lamb)
    ax.plot(x, st[:, 0], color=LAMBC, lw=2.2, marker="o", ms=4, mec="white", zorder=3)
    for tau, col in TAUS:
        for i, key in enumerate(("bd", "dis")):
            a = axes[i, j]
            st = series(r, joint(tau, key))
            ok = ~np.isnan(st[:, 0])
            a.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.15, lw=0, zorder=2)
            a.plot(x[ok], st[ok, 0], color=col, lw=2.2, marker="o", ms=4, mec="white", zorder=3)
    axes[0, j].set_ylim(0.2, 1.02)
    axes[1, j].set_ylim(0, 0.3)
    axes[0, j].set_title(f"LoRA-XS r = {r}", loc="left", fontsize=11.5, color=INK)
    axes[1, j].set_xlabel("Training examples n")
    for a in axes[:, j]:
        a.set_xscale("log")
        a.set_xticks(NS)
        a.set_xticklabels(["1k", "2k", "3k", "4k", "8k", "12k", "16k", "20k", "25k"], fontsize=8.5)
        a.minorticks_off()
        a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
axes[0, 0].set_ylabel("Trained adapter: B + D", color=INK)
axes[1, 0].set_ylabel("Disagreement rate", color=INK)
h = [Line2D([], [], color=c, lw=2.2, marker="o", ms=4, mec="white", label=f"τ = {t}") for t, c in TAUS]
h.append(Line2D([], [], color=LAMBC, lw=2.2, marker="o", ms=4, mec="white", label="Lamb et al."))
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=4, frameon=False, fontsize=10,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT, dpi=160, facecolor="white")
