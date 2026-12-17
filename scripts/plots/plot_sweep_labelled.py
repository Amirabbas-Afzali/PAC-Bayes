"""n-sweep: the trained adapter's certificate with labels of the disagreeing prompts only.

    python scripts/plots/plot_sweep_labelled.py <model dir> <out.png>

Lines (mean over seeds, band min-max): Lamb et al.; behavioural code (tau = 0.05, rounded adapter);
the trained adapter's certificate B + D without labels (joint-optimised pick); and B + bound on
R(w) - R(w_hat) with the labels of all / 100 / 50 disagreeing fresh prompts (preserve_labelled.json).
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
LINES = [("lamb", "Lamb et al.", "#9a9a9a", "-"),
         ("plain", "Behavioural code (τ = 0.05)", "#f2a541", "-"),
         ("unlab", "Trained adapter: B + D, no labels", "#c0392b", "-"),
         ("all", "Trained adapter, labels of all disagreements", "#1f5f8b", "-"),
         ("100", "Trained adapter, labels of 100 disagreements", "#3f8fc4", (0, (5, 2))),
         ("50", "Trained adapter, labels of 50 disagreements", "#86bde3", (0, (2, 2)))]


def value(r, n, s, kind):
    if kind == "lamb":
        ss = f"_ss{s - 1}" if s > 1 else ""
        fs = glob.glob(f"{ROOT}/loraxs_r{r}_n_{n}{ss}_s_{s}/quantized_b_*/final_results.json")
        return min(json.load(open(f))["pac_bayes"]["bounds"]["Catoni"] for f in fs) if fs else None
    d = f"{ROOT}/sweep/loraxs_r{r}_n_{n}_e6_s_{s}"
    try:
        if kind == "plain":
            p = json.load(open(f"{d}/preserve.json"))
            t = [x for x in p["results"] if x["tau"] == 0.05]
            return occam_bound(t[0]["train_risk"], p["n"], t[0]["code"], 0.05) if t else None
        if kind == "unlab":
            p = json.load(open(f"{d}/preserve_joint.json"))
            t = p["results"][0]
            return t["B"] + t["D"][str(p["m"])]["D"]
        p = json.load(open(f"{d}/preserve_labelled.json"))
        t = [x for x in p["results"] if x["tau"] == "joint"][0]
        return t["labelled"][kind]["B_plus_gap"]
    except FileNotFoundError:
        return None


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, len(RS), figsize=(11.8, 5.0), sharey=True)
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
        if not ok.any():
            continue
        ax.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.12, lw=0, zorder=2)
        ax.plot(x[ok], st[ok, 0], color=col, lw=2.2, ls=ls, marker="o", ms=4, mec="white", zorder=3)
    ax.set_ylim(0.2, 1.02)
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
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=2, frameon=False, fontsize=9.8,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.83))
fig.savefig(OUT, dpi=160, facecolor="white")
