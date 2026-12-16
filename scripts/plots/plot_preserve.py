"""Preserving the deployed model: best bound subject to a cap on the training-error increase.

    python scripts/plots/plot_preserve.py <trajectory dir> <out.png>

For each cap tau on (training error of the rounded adapter - training error of the trained adapter):
searched = best exact bound among roundings within the cap (exact errors, step 12); estimated = best
predicted bound among roundings whose *predicted* increase is within the cap (step 14), certified with
its exact error. Top: held-out error of the certified adapter. Bottom: its bound.
"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TR, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
SEARCH, EST, LAMBC = "#6a4ce2", "#eb6834", "#00b894"
RUNS = [("r2_n_4000", "LoRA-XS r = 2, n = 4,000"), ("r2_n_8000", "LoRA-XS r = 2, n = 8,000"),
        ("r4_n_4000", "LoRA-XS r = 4, n = 4,000"), ("r4_n_8000", "LoRA-XS r = 4, n = 8,000")]
LAMB = {"r2_n_4000": 0.702, "r2_n_8000": 0.535, "r4_n_4000": 0.771, "r4_n_8000": 0.611}
TAUS = np.round(np.arange(0.0, 0.1201, 0.0025), 4)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), sharey="row")
for j, (key, title) in enumerate(RUNS):
    d = f"{TR}/loraxs_{key}_e6_s_1"
    p = json.load(open(f"{d}/whitened_v2.json"))
    rows = [r for r in p["rows"] if r["kind"] == "whitened"]
    un = [r for r in p["rows"] if r["kind"] != "whitened"][0]
    sel = json.load(open(f"{d}/select.json"))
    pred = {(r["gamma"], round(r["s"], 10)): r for r in sel["rows"]}
    r_lin = sel["train_risk_at_w_linearisation"]
    cur = {"search": [], "est": []}
    for t in TAUS:
        ok = [r for r in rows if r["train_risk"] - un["train_risk"] <= t + 1e-12]
        cur["search"].append(min(ok, key=lambda r: r["bound"]) if ok else None)
        okp = [r for r in rows if (r["gamma"], round(r["s"], 10)) in pred
               and pred[(r["gamma"], round(r["s"], 10))]["pred_train"] - r_lin <= t + 1e-12]
        cur["est"].append(min(okp, key=lambda r: pred[(r["gamma"], round(r["s"], 10))]["pred_bound"])
                          if okp else None)
    for i, field in enumerate(("heldout_risk", "bound")):
        ax = axes[i, j]
        if i == 1:
            ax.axhspan(0.5, 1.02, color=SHADE, zorder=0)
            ax.axhline(LAMB[key], color=LAMBC, lw=1.6, ls=(0, (6, 2)), zorder=2)
        else:
            ax.axhline(un["heldout_risk"], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), zorder=2)
            ax.set_title(title, loc="left", fontsize=11, color=INK)
        for m, col, ls in (("search", SEARCH, "-"), ("est", EST, (0, (4, 2)))):
            xs = [t for t, r in zip(TAUS, cur[m]) if r is not None]
            ys = [r[field] for r in cur[m] if r is not None]
            ax.plot(xs, ys, color=col, lw=2.2, ls=ls, drawstyle="steps-post", zorder=4)
        ax.set_xlim(0, 0.12)
        ax.set_ylim((0.1, 0.4) if i == 0 else (0.3, 0.8))
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 1:
            ax.set_xlabel("Allowed training-error increase")
axes[0, 0].set_ylabel("Held-out error of the certified adapter", color=INK)
axes[1, 0].set_ylabel("Certified bound (kl⁻¹)", color=INK)
h = [Line2D([], [], color=SEARCH, lw=2.2, label="Searched (exact errors)"),
     Line2D([], [], color=EST, lw=2.2, ls=(0, (4, 2)), label="Estimated (one gradient pass)"),
     Line2D([], [], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), label="Trained adapter, held-out error"),
     Line2D([], [], color=LAMBC, lw=1.6, ls=(0, (6, 2)), label="Lamb et al. (their code)")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.05, 1.0), ncol=4, frameon=False, fontsize=9.8,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT, dpi=160, facecolor="white")
