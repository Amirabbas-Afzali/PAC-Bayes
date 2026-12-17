"""n-sweep: the rounded adapter (tau = 0.05) with a certified loss, for fewer fresh prompts.

    python scripts/plots/plot_sweep_fresh.py <model dir> <out.png>

Top: certified bound: Lamb et al.; behavioural code (tau = 0.05; delta = 0.05); the same with a
certified loss (B at delta/2; does not depend on the number m of fresh prompts).
Bottom: the certified loss D (kl bound on the disagreement rate at delta/2) for m = 2,000, 1,000,
500 fresh unlabelled prompts (prefixes of the same random order), and the actual held-out loss
against the trained adapter. Mean over 3 seeds; bands: min to max.
"""
import glob
import json
import sys

import matplotlib
import matplotlib.colors
import matplotlib.cm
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
TEAL = "#1f9e89"  # tau = 0.01
TOP = [("lamb", "Lamb et al.", "#9a9a9a", "-"),
       ("plain", "Behavioural code (τ = 0.05)", "#f2a541", "-"),
       ("cert", "Behavioural code (τ = 0.05), with certified loss", "#5b3ab0", (0, (5, 2))),
       ("plain|0.01", "Behavioural code (τ = 0.01)", TEAL, "-")]
MS = (500, 1000, 2000)  # fresh unlabelled prompts; colour = m (colour bar)
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("m", ["#c4b5ec", "#6a4bc4", "#2a124f"])
MNORM = matplotlib.colors.LogNorm(vmin=400, vmax=2500)
BOTTOM = [(f"D{m}", f"Trained adapter's held-out error + certified loss D, {m:,} prompts", CMAP(MNORM(m)), "-")
          for m in MS] + \
         [("D2000|0.01", "τ = 0.01: trained adapter's held-out error + D (2,000 prompts)", TEAL,
           (0, (5, 2))),
          ("held", "Behavioural code (τ = 0.05), held-out error", "#f2a541", "-"),
          ("held|0.01", "Behavioural code (τ = 0.01), held-out error", TEAL, "-"),
          ("trained", "Trained adapter, held-out error", INK2, (0, (6, 2, 1, 2)))]


def value(r, n, s, kind):
    if kind == "lamb":
        ss = f"_ss{s - 1}" if s > 1 else ""
        fs = glob.glob(f"{ROOT}/loraxs_r{r}_n_{n}{ss}_s_{s}/quantized_b_*/final_results.json")
        return min(json.load(open(f))["pac_bayes"]["bounds"]["Catoni"] for f in fs) if fs else None
    try:
        p = json.load(open(f"{ROOT}/sweep/loraxs_r{r}_n_{n}_e6_s_{s}/preserve.json"))
    except FileNotFoundError:
        return None
    kind, tau = (kind.split("|")[0], float(kind.split("|")[1])) if "|" in kind else (kind, 0.05)
    t = [x for x in p["results"] if x["tau"] == tau]
    if not t:
        return None
    t = t[0]
    if kind == "plain":
        return occam_bound(t["train_risk"], p["n"], t["code"], 0.05)
    if kind == "cert":
        return t["B"]
    if kind == "held":
        return t["heldout_risk"]
    if kind == "trained":
        return p["deployed"]["heldout_risk"]
    # D bounds R(w_hat) - R(w); drawn on top of the trained adapter's held-out error, so the gap to
    # the dash-dot line is D and the gap of the yellow line is the actual loss
    return p["deployed"]["heldout_risk"] + t["D"][kind[1:]]["D"]


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, len(RS), figsize=(11.8, 8.4), sharex=True, sharey="row")
x = np.array(NS)
for i, lines in enumerate((TOP, BOTTOM)):
    for j, r in enumerate(RS):
        ax = axes[i, j]
        if i == 0:
            ax.axhspan(0.5, 1.05, color=SHADE, zorder=0)
        for kind, _, col, ls in lines:
            st = []
            for n in NS:
                v = [y for y in (value(r, n, s, kind) for s in SEEDS) if y is not None]
                st.append((np.mean(v), min(v), max(v)) if v else (np.nan,) * 3)
            st = np.array(st)
            ok = ~np.isnan(st[:, 0])
            ax.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.13, lw=0, zorder=2)
            ax.plot(x[ok], st[ok, 0], color=col, lw=2.2, ls=ls, marker="o", ms=4, mec="white", zorder=3)
        ax.set_ylim((0.2, 1.02) if i == 0 else (0.1, 0.7))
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
axes[0, 0].set_ylabel("Certified bound", color=INK)
axes[1, 0].set_ylabel("Held-out error", color=INK)
h = [Line2D([], [], color=c, lw=2.2, ls=ls, marker="o", ms=4, mec="white", label=l)
     for _, l, c, ls in TOP + BOTTOM if not (_.startswith("D") and "|" not in _)]
h.insert(3, Line2D([], [], color=CMAP(MNORM(1000)), lw=2.2, marker="o", ms=4, mec="white",
                   label="τ = 0.05: trained adapter's held-out error + D (colour: prompts)"))
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=2, frameon=False, fontsize=9.2,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 0.88, 0.84))
pos = axes[1, -1].get_position()
cax = fig.add_axes([0.9, pos.y0, 0.013, pos.height])
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=MNORM, cmap=CMAP), cax=cax)
cb.set_ticks(list(MS)); cb.set_ticklabels([f"{m:,}" for m in MS]); cb.minorticks_off()
cb.set_label("Unlabelled prompts", color=INK2)
cb.outline.set_visible(False)
fig.savefig(OUT, dpi=160, facecolor="white")
