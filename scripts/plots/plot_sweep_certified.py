"""n-sweep: the tau = 0.05 rounded adapter's bound, without (delta = 0.05) and with a certified loss
(B at delta/2, the other delta/2 for D on 2,000 fresh unlabelled prompts).

    python scripts/plots/plot_sweep_certified.py <model dir> <out.png>
"""
import glob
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
PLAIN = ("plain", "Behavioural code (τ = 0.05)", "#f2a541", "-")
CERT = ("cert", "Behavioural code (τ = 0.05), with certified loss (2,000 unlabelled prompts)", "#a55f12",
        (0, (5, 2)))
JOINT = ("joint", "Trained adapter, joint guarantee (τ = 0.05, 2,000 unlabelled prompts)", "#6b3410",
         (0, (5, 2)))
JOPT = ("jopt", "Trained adapter, joint guarantee, rounding chosen by predicted B + D (2,000 unlabelled prompts)",
        "#c0392b", "-")
LAMB = ("lamb", "Lamb et al.", "#9a9a9a", "-")
ROWS = [[LAMB, PLAIN, CERT], [LAMB, PLAIN, JOINT, JOPT]]  # top: same bound +- certified loss; bottom: vs B + D


def value(r, n, s, kind):
    if kind == "lamb":
        ss = f"_ss{s - 1}" if s > 1 else ""
        fs = glob.glob(f"{ROOT}/loraxs_r{r}_n_{n}{ss}_s_{s}/quantized_b_*/final_results.json")
        return min(json.load(open(f))["pac_bayes"]["bounds"]["Catoni"] for f in fs) if fs else None
    if kind == "jopt":
        try:
            p = json.load(open(f"{ROOT}/sweep/loraxs_r{r}_n_{n}_e6_s_{s}/preserve_joint.json"))
        except FileNotFoundError:
            return None
        t = p["results"][0]
        return t["B"] + t["D"][str(p["m"])]["D"]
    try:
        p = json.load(open(f"{ROOT}/sweep/loraxs_r{r}_n_{n}_e6_s_{s}/preserve.json"))
    except FileNotFoundError:
        return None
    t = [x for x in p["results"] if x["tau"] == 0.05]
    if not t:
        return None
    t = t[0]
    if kind == "plain":
        return occam_bound(t["train_risk"], p["n"], t["code"], 0.05)
    return t["B"] if kind == "cert" else t["B"] + t["D"][str(p["m"])]["D"]


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, len(RS), figsize=(11.8, 8.6), sharey=True, sharex=True)
x = np.array(NS)
for i, lines in enumerate(ROWS):
    for j, r in enumerate(RS):
        ax = axes[i, j]
        ax.axhspan(0.5, 1.05, color=SHADE, zorder=0)
        for kind, _, col, ls in lines:
            st = []
            for n in NS:
                v = [y for y in (value(r, n, s, kind) for s in SEEDS) if y is not None]
                st.append((np.mean(v), min(v), max(v)) if v else (np.nan,) * 3)
            st = np.array(st)
            ok = ~np.isnan(st[:, 0])
            ax.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.15, lw=0, zorder=2)
            ax.plot(x[ok], st[ok, 0], color=col, lw=2.2, ls=ls, marker="o", ms=4, mec="white", zorder=3)
        ax.set_ylim(0.2, 1.02)
        if i == 0:
            ax.set_title(f"LoRA-XS r = {r}", loc="left", fontsize=11.5, color=INK)
        else:
            ax.set_xlabel("Training examples n")
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels(["1k", "2k", "3k", "4k", "8k", "12k", "16k", "20k", "25k"], fontsize=8.5)
        ax.minorticks_off()
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[i, 0].set_ylabel("Certified bound", color=INK)
h = [Line2D([], [], color=c, lw=2.2, ls=ls, marker="o", ms=4, mec="white", label=l)
     for _, l, c, ls in (LAMB, PLAIN, CERT, JOINT, JOPT)]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=1, frameon=False, fontsize=10,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(OUT, dpi=160, facecolor="white")
