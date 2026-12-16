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
           ("tau05", "Behavioural code (estimated pick, τ = 0.05)", "#f7c873"),
           ("tau10", "Behavioural code (estimated pick, τ = 0.10)", "#f29a3d")]

if len(sys.argv) > 3 and sys.argv[3] == "nosearch":  # single-shot methods only
    METHODS = [("lamb_xs", "Lamb et al., LoRA-XS", "#c2c2c2"),
               ("est", "Behavioural code", "#eb6834"),
               ("tau05", "Behavioural code (τ = 0.05)", "#f2a541"),
               ("joint", "Trained adapter, joint guarantee (τ = 0.05, 1,000 unlabelled prompts)", "#b8732a")]
JOINT_M = "1000"


def tau_pick(base, tau):
    """Estimated pick under a training-error cap tau (select.json predictions), with its exact training
    and held-out error and code (whitened_v2.json, same menu), bound at the full delta."""
    sel = json.load(open(base + "/select.json"))
    v2 = json.load(open(base + "/whitened_v2.json"))
    exact = {(r["gamma"], round(r["s"], 10)): r for r in v2["rows"] if r["kind"] == "whitened"}
    ok = [r for r in sel["rows"] if r["pred_train"] - sel["train_risk_at_w_linearisation"] <= tau + 1e-12
          and (r["gamma"], round(r["s"], 10)) in exact]
    e = exact[(lambda r: (r["gamma"], round(r["s"], 10)))(min(ok, key=lambda r: r["pred_bound"]))]
    return occam_bound(e["train_risk"], v2["n"], e["code"]["total"], 0.05), e["heldout_risk"]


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
    t = [r for r in pv["results"] if r["tau"] == 0.05][0]  # re-evaluated pick (step 15)
    vals[key]["tau05"] = (occam_bound(t["train_risk"], pv["n"], t["code"], 0.05), t["heldout_risk"])
    assert abs(tau_pick(base, 0.05)[0] - vals[key]["tau05"][0]) < 2e-3, key  # offline pick agrees
    vals[key]["tau10"] = tau_pick(base, 0.10)
    vals[key]["deployed"] = pv["deployed"]["heldout_risk"]
    if any(m[0] == "joint" for m in METHODS):  # B at delta/2 + D on 1,000 fresh prompts at delta/2
        vals[key]["joint"] = (t["B"] + t["D"][JOINT_M]["D"], pv["deployed"]["heldout_risk"])
        vals[key]["joint_B"] = t["B"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(12, 5.6))
ax.axhspan(0.5, 0.85, color=SHADE, zorder=0)
w = 0.16
for g, (key, lab) in enumerate(RUNS):
    for m, (mk, _, col) in enumerate(METHODS):
        x = g + (m - (len(METHODS) - 1) / 2) * w
        b, h = vals[key][mk]
        if mk == "joint":  # stacked: B (solid) + D (hatched)
            b0 = vals[key]["joint_B"]
            ax.bar(x, b0, w * 0.9, color=col, zorder=3)
            ax.bar(x, b - b0, w * 0.9, bottom=b0, color="white", edgecolor=col, hatch="////", lw=1.2,
                   zorder=3)
        else:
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
if any(m[0] == "joint" for m in METHODS):
    h.append(Patch(facecolor="white", edgecolor="#b8732a", hatch="////",
                   label="D: certified loss vs the trained adapter"))
h.append(Line2D([], [], color=INK, lw=2.2, label="Held-out error of the certified adapter"))
h.append(Line2D([], [], color=INK2, lw=1.4, ls=(0, (6, 2, 1, 2)), label="Held-out error of the trained adapter"))
ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0, 1.16), ncol=3, frameon=False, fontsize=9.5,
          labelcolor=INK)
fig.tight_layout()
fig.savefig(OUT, dpi=160, facecolor="white")
print("ok")
