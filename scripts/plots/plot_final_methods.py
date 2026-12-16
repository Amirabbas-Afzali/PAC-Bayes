"""All coding methods at n = 4,000 / 8,000 against their code length.

    python scripts/plots/plot_final_methods.py <trajectory dir> <out.png>

Top: training (solid) and held-out (dashed) error of each certified adapter. Bottom: certified bound
(solid) and held-out error (dashed). x: code length in nats. Each method's curve is its menu at the
metric power (or projection) that gives its best certificate, one point per resolution / k.
"""
import glob
import os
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TR, OUT = sys.argv[1], sys.argv[2]
BY_K = len(sys.argv) > 3 and sys.argv[3] == "k"  # x = directions used (as in the earlier figures)
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
EST = "#eb6834"  # behavioural code, estimated pick (select_certify.py)
C = {"v2": "#6a4ce2"}  # behavioural code only (projection dropped from the figure)
if BY_K:
    C["est"] = EST
LAB = {"proj": "Fisher projection (√-scaled steps)", "v2": "Behavioural code (full search)",
       "est": "Behavioural code (estimated pick)",
       "fs": "Behavioural code + Fisher-subspace training"}
RUNS = [("r2_n_4000", "LoRA-XS r = 2, n = 4,000"), ("r2_n_8000", "LoRA-XS r = 2, n = 8,000"),
        ("r4_n_4000", "LoRA-XS r = 4, n = 4,000"), ("r4_n_8000", "LoRA-XS r = 4, n = 8,000")]
LAMB = {"r2_n_4000": 0.702, "r2_n_8000": 0.535, "r4_n_4000": 0.771, "r4_n_8000": 0.611}


def est_curve(base, ks):
    """At each k: the entry with the best predicted bound among those using at most k directions
    (select.json), with its exact training error, held-out error and bound (whitened_v2.json)."""
    sel = json.load(open(base + "/select.json"))
    exact = {(r["gamma"], round(r["s"], 10)): r for r in json.load(open(base + "/whitened_v2.json"))["rows"]
             if r["kind"] == "whitened"}
    rows = [(p, exact[(p["gamma"], round(p["s"], 10))]) for p in sel["rows"]
            if (p["gamma"], round(p["s"], 10)) in exact]
    rr = [min([pe for pe in rows if pe[0]["nonzero"] <= k], key=lambda pe: pe[0]["pred_bound"])[1]
          for k in ks]
    pick = min(rows, key=lambda pe: pe[0]["pred_bound"])[1]
    return (list(ks), [r["train_risk"] for r in rr], [r["heldout_risk"] for r in rr],
            [r["bound"] for r in rr], pick)


def v2_curve(path, ks=None):
    p = json.load(open(path))
    rows = [r for r in p["rows"] if r["kind"] == "whitened"]
    best = min(rows, key=lambda r: r["bound"])
    if ks is not None:  # best certificate using at most k non-zero directions, for each k
        rr = [min([r for r in rows if r["code"]["nonzero"] <= k], key=lambda r: r["bound"]) for k in ks]
        return (list(ks), [r["train_risk"] for r in rr], [r["heldout_risk"] for r in rr],
                [r["bound"] for r in rr], best)
    rr = sorted([r for r in rows if r["gamma"] == best["gamma"]], key=lambda r: r["code"]["total"])
    return ([r["code"]["total"] for r in rr], [r["train_risk"] for r in rr],
            [r["heldout_risk"] for r in rr], [r["bound"] for r in rr], best)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), sharey="row")
summary = []
for j, (key, title) in enumerate(RUNS):
    base = f"{TR}/loraxs_{key}_e6_s_1"
    pp = json.load(open(base + "/projection.json"))
    ks_all = pp["ks"]
    if BY_K:
        pr = [[r for r in pp["rows"] if r["kind"] == "fisher_sqrt" and r["k"] == k][0] for k in ks_all]
    else:
        pr = sorted([r for r in pp["rows"] if r["kind"] == "fisher_sqrt"], key=lambda r: r["codes"]["iso"])
    curves = {"proj": ([r["k"] for r in pr] if BY_K else [r["codes"]["iso"] for r in pr], [r["train_risk"] for r in pr],
                       [r["heldout_risk"] for r in pr], [r["bounds"]["iso"] for r in pr],
                       min(pr, key=lambda r: r["bounds"]["iso"]))}
    KS = [4, 8, 16, 32, 64, 128, 256, 512]  # same k axis in every column
    kk = KS if BY_K else None
    curves["v2"] = v2_curve(base + "/whitened_v2.json", kk)
    if BY_K and os.path.exists(base + "/select.json"):
        curves["est"] = est_curve(base, KS)
    full = [r for r in pp["rows"] if r["kind"] == "full"][0]
    summary.append((title, {m: (c[4]["bound"] if m != "proj" else c[4]["bounds"]["iso"]) for m, c in curves.items()}))
    for i in (0, 1):
        ax = axes[i, j]
        if i == 1:
            ax.axhspan(0.5, 1.02, color=SHADE, zorder=0)
        for m, col in C.items():
            if m not in curves:
                continue
            x, tr, ho, bd, _ = curves[m]
            ax.plot(x, tr if i == 0 else bd, color=col, lw=2.2, marker="o", ms=4.5, mec="white", mew=1,
                    zorder=4)
            ax.plot(x, ho, color=col, lw=1.5, ls=(0, (4, 2)), marker="o", ms=3.5, mfc="white", mec=col,
                    mew=1.1, zorder=4)
        if i == 0:
            ax.axhline(pp["pi_ref"]["train_risk"], color=INK, lw=1.2, ls=(0, (5, 3)), zorder=2)
            ax.axhline(full["train_risk"], color=INK2, lw=1.2, ls=(0, (1, 2)), zorder=2)
        else:
            ax.axhline(LAMB[key], color="#00b894", lw=1.6, ls=(0, (6, 2)), zorder=2)
            sel = base + "/select.json"
            if not BY_K and os.path.exists(sel):
                ax.axhline(json.load(open(sel))["certificate"]["bound"], color=EST, lw=1.6,
                           ls=(0, (6, 2)), zorder=3)
            ax.axhline(full["heldout_risk"], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), zorder=2)
        if BY_K:
            ax.set_xscale("log", base=2)
            ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS], fontsize=8.5)
            ax.set_xlim(3.4, 600)
            ax.minorticks_off()
        else:
            ax.set_xscale("log")
            ax.set_xlim(8, 4000)
        ax.set_ylim(0, 1.02)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_title(title, loc="left", fontsize=11, color=INK)
        else:
            ax.set_xlabel("k: directions used" if BY_K else "Code length (nats)")
axes[0, 0].set_ylabel("Error of the certified adapter", color=INK)
axes[1, 0].set_ylabel("Certified bound (kl⁻¹)", color=INK)
h = [Line2D([], [], color=C[m], lw=2.2, marker="o", mec="white", label=LAB[m]) for m in C]
if not BY_K:
    h.append(Line2D([], [], color=EST, lw=1.6, ls=(0, (6, 2)), label="Behavioural code (estimated pick)"))
h += [Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 3)), label="π_ref (top row)"),
      Line2D([], [], color=INK2, lw=1.2, ls=(0, (1, 2)), label="Unprojected adapter (top row)"),
      Line2D([], [], color="#00b894", lw=1.6, ls=(0, (6, 2)), label="Lamb et al. (their code)"),
      Line2D([], [], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), label="Unprojected adapter, held-out error"),
      Line2D([], [], color=INK2, lw=2.2, marker="o", mec="white", label="Training error (top) / bound (bottom)"),
      Line2D([], [], color=INK2, lw=1.5, ls=(0, (4, 2)), marker="o", mfc="white", mec=INK2, label="Held-out error")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.05, 1.0), ncol=4, frameon=False, fontsize=9.8,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT, dpi=160, facecolor="white")
for t, s in summary:
    print(t, {k: round(v, 3) for k, v in s.items()})
