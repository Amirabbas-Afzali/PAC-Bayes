"""Scaled n-sweep (any model, dataset, adapters): the rounded adapter (tau = 0.05) with its
certified loss, as plot_sweep_fresh.py, one column per adapter.

    python scripts/plots/plot_scale.py <model dir> <out.png> [adapter tags] [preserve file]

adapter tags: comma list (default: every tag with results, in scale_grid.sh's order);
preserve file: default preserve_damped.json (24_scale_ours.sh). Missing points are left out.

Top: certified bound: Lamb et al.; behavioural code (tau = 0.05; delta = 0.05); the same with a
certified loss (B at delta/2; does not depend on the number m of fresh prompts).
Bottom: the certified loss D (kl bound on the disagreement rate at delta/2) for m = 2,000, 1,000,
500 fresh unlabelled prompts (prefixes of the same random order), and the actual held-out loss
against the trained adapter. Mean over 3 seeds; bands: min to max.
"""
import glob
import os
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
ORDER = ("loraxs_r2", "loraxs_r4", "loraxs_r8", "tinylora_u4_svdr4_tied", "vera_r256", "lora_r1")
TITLES = {"loraxs_r2": "LoRA-XS r = 2", "loraxs_r4": "LoRA-XS r = 4", "loraxs_r8": "LoRA-XS r = 8",
          "tinylora_u4_svdr4_tied": "TinyLoRA u = 4", "vera_r256": "VeRA r = 256", "lora_r1": "LoRA r = 1"}
PRESERVE = sys.argv[4] if len(sys.argv) > 4 else "preserve_damped.json"
DATASET = {"Aegis-AI-Content-Safety-Dataset-2.0": "Aegis 2.0"}.get(
    os.path.basename(os.path.dirname(os.path.normpath(ROOT))),
    os.path.basename(os.path.dirname(os.path.normpath(ROOT))))
MODEL = {"Llama-Guard-3-1B": "Llama Guard 3 1B", "Qwen3Guard-Gen-0.6B": "Qwen3Guard 0.6B",
         "Qwen3Guard-Gen-4B": "Qwen3Guard 4B"}.get(
    os.path.basename(os.path.normpath(ROOT)), os.path.basename(os.path.normpath(ROOT)))
if len(sys.argv) > 3 and sys.argv[3]:
    RS = tuple(sys.argv[3].split(","))
else:
    RS = tuple(t for t in ORDER if glob.glob(f"{ROOT}/sweep/{t}_n_*_e6_s_*/{PRESERVE}"))
NS_ALL = (1000, 2000, 3000, 4000, 8000, 12000, 16000, 20000, 24984)
# only the n with at least one run of ours (a smaller grid, e.g. a larger model, keeps a tight axis)
NS = tuple(n for n in NS_ALL if any(glob.glob(f"{ROOT}/sweep/{t}_n_{n}_e6_s_*/{PRESERVE}") for t in RS))
SEEDS = (1, 2, 3)
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
TOP = [("lamb", "Lamb et al.", "#9a9a9a", "-"),
       ("plain", "Behavioural code (τ = 0.05)", "#f2a541", "-"),
       ("cert", "Behavioural code (τ = 0.05), with certified loss", "#5b3ab0", (0, (5, 2)))]
MS = (500, 1000, 2000)  # fresh unlabelled prompts; colour = m (colour bar)
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("m", ["#c4b5ec", "#6a4bc4", "#2a124f"])
MNORM = matplotlib.colors.LogNorm(vmin=400, vmax=2500)
BOTTOM = [(f"D{m}", f"Trained adapter's held-out error + certified loss D, {m:,} prompts", CMAP(MNORM(m)), "-")
          for m in MS] + \
         [("held", "Behavioural code (τ = 0.05), held-out error", "#f2a541", "-"),
          ("trained", "Trained adapter, held-out error", INK2, (0, (6, 2, 1, 2)))]


def value(r, n, s, kind):
    if kind == "lamb":
        ss = f"_ss{s - 1}" if s > 1 else ""
        fs = glob.glob(f"{ROOT}/{r}_n_{n}{ss}_s_{s}/quantized_b_*/final_results.json")
        return min(json.load(open(f))["pac_bayes"]["bounds"]["Catoni"] for f in fs) if fs else None
    try:
        p = json.load(open(f"{ROOT}/sweep/{r}_n_{n}_e6_s_{s}/{PRESERVE}"))
    except FileNotFoundError:
        return None
    t = [x for x in p["results"] if x["tau"] == 0.05]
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
# up to 2 adapters: one column each (bounds on top, held-out below); more: one row per adapter
TALL = len(RS) > 2
if TALL:
    fig, axes_ = plt.subplots(len(RS), 2, figsize=(12.8, 1.4 + 3.5 * len(RS)), sharex=True,
                              sharey="col", squeeze=False)
    axes = axes_.T  # axes[i, j]: i = bound / held-out, j = adapter
else:
    fig, axes = plt.subplots(2, len(RS), figsize=(1.0 + 5.4 * len(RS), 8.4), sharex=True,
                             sharey="row", squeeze=False)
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
            if not ok.any():
                continue
            ax.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.13, lw=0, zorder=2)
            ax.plot(x[ok], st[ok, 0], color=col, lw=2.2, ls=ls, marker="o", ms=4, mec="white", zorder=3)
        ax.set_ylim((0.1, 1.02) if i == 0 else (0.05, 0.7))
        if i == 0:
            ax.set_title(f"{MODEL} · {DATASET} · {TITLES.get(r, r)}", loc="left", fontsize=11.5,
                         color=INK)
        if (not TALL and i == 1) or (TALL and j == len(RS) - 1):
            ax.set_xlabel("Training examples n")
        if TALL:
            ax.set_ylabel("Certified bound" if i == 0 else "Held-out error / upper bound",
                          color=INK, fontsize=9.5)
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xlim(NS[0] / 1.12, NS[-1] * 1.12)
        ax.set_xticklabels([f"{round(n / 1000)}k" for n in NS], fontsize=8.5)
        ax.minorticks_off()
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
if not TALL:
    axes[0, 0].set_ylabel("Certified bound", color=INK)
    axes[1, 0].set_ylabel("Held-out error / upper bound", color=INK)
h = [Line2D([], [], color=c, lw=2.2, ls=ls, marker="o", ms=4, mec="white", label=l)
     for _, l, c, ls in TOP + BOTTOM if not _.startswith("D")]
h.insert(3, Line2D([], [], color=CMAP(MNORM(1000)), lw=2.2, marker="o", ms=4, mec="white",
                   label="Behavioural code (τ = 0.05), test-error upper bound"))
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=2, frameon=False, fontsize=9.6,
           labelcolor=INK)
W, H = fig.get_figwidth(), fig.get_figheight()
fig.tight_layout(rect=(0, 0, 1 - 1.1 / W, 1 - 1.25 / H))
pos = axes[1, -1].get_position()
top = axes[1, 0].get_position()
cax = (fig.add_axes([pos.x1 + 0.2 / W, pos.y0, 0.13 / W, top.y1 - pos.y0]) if TALL
       else fig.add_axes([pos.x1 + 0.2 / W, pos.y0, 0.13 / W, pos.height]))
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=MNORM, cmap=CMAP), cax=cax)
cb.set_ticks(list(MS)); cb.set_ticklabels([f"{m:,}" for m in MS]); cb.minorticks_off()
cb.set_label("Unlabelled prompts", color=INK2)
cb.outline.set_visible(False)
fig.savefig(OUT, dpi=160, facecolor="white")
