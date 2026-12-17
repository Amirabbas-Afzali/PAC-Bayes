"""n-sweep: certified bounds and held-out errors against n, for LoRA-XS r = 2, 4, 8 (3 seeds).

    python scripts/plots/plot_sweep.py <model dir> <out.png>
    (model dir: results/isambard/experiments/Aegis-AI-Content-Safety-Dataset-2.0/Llama-Guard-3-1B)

Top: certified bound. Lamb et al. (his pipeline, best Catoni bound over 2/3/4 bits), our behavioural
code (estimated pick, select.json), the same with the training-error cap tau = 0.05 (preserve.json,
bound at the full delta), and the joint guarantee for the trained adapter (B at delta/2 + D on 2,000
fresh prompts at delta/2). Bottom: held-out error of the certified adapters, of the trained adapter
and of pi_ref. Lines: mean over seeds; bands: min to max. Also prints a table.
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
RS = (2, 4, 8)
PLOT_METHODS = None  # set below: METHODS without the joint guarantee
PLOT_RS = (2, 4)  # r = 8 left out of the figure for now (Fisher rank < u; see notes)
NS = (1000, 2000, 3000, 4000, 8000, 12000, 16000, 20000, 24984)
SEEDS = (1, 2, 3)
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
METHODS = [("lamb", "Lamb et al.", "#9a9a9a", "-"),
           ("est", "Behavioural code", "#eb6834", "-"),
           ("tau", "Behavioural code (τ = 0.05)", "#f2a541", "-"),
           ("joint", "Trained adapter, joint guarantee (τ = 0.05, 2,000 unlabelled prompts)", "#8c4a17",
            (0, (5, 2)))]

PLOT_METHODS = [m for m in METHODS if m[0] != "joint"]  # the joint guarantee stays in the table only


def lamb_bound(r, n, seed):
    ss = f"_ss{seed - 1}" if seed > 1 else ""
    fs = glob.glob(f"{ROOT}/loraxs_r{r}_n_{n}{ss}_s_{seed}/quantized_b_*/final_results.json")
    return min(json.load(open(f))["pac_bayes"]["bounds"]["Catoni"] for f in fs) if fs else None


def ours(r, n, seed):
    d = f"{ROOT}/sweep/loraxs_r{r}_n_{n}_e6_s_{seed}"
    try:
        sel = json.load(open(f"{d}/select.json"))
        pv = json.load(open(f"{d}/preserve.json"))
        tr = json.load(open(f"{d}/trajectory.json"))
    except FileNotFoundError:
        return None
    c = sel["certificate"]
    ref = [x for x in tr["rows"] if x["epoch"] == -1.0][0]
    out = {"est": (c["bound"], c["heldout_risk"]), "trained": pv["deployed"]["heldout_risk"],
           "pi_ref": ref["heldout_risk"]}
    t = [x for x in pv["results"] if x["tau"] == 0.05]
    if t:  # missing when no rounding is predicted within the cap
        t = t[0]
        out["tau"] = (occam_bound(t["train_risk"], pv["n"], t["code"], 0.05), t["heldout_risk"])
        out["joint"] = (t["B"] + t["D"][str(pv["m"])]["D"], pv["deployed"]["heldout_risk"])
    return out


data = {}
for r in RS:
    for n in NS:
        for s in SEEDS:
            o = ours(r, n, s)
            lb = lamb_bound(r, n, s)
            if o is not None:
                o["lamb"] = (lb, None)
                data[(r, n, s)] = o
            elif lb is not None:
                data[(r, n, s)] = {"lamb": (lb, None)}


def stat(r, key, i=0):
    """mean, min, max over seeds of data[...][key][i] (or data[...][key] if scalar), per n."""
    out = []
    for n in NS:
        v = []
        for s in SEEDS:
            x = data.get((r, n, s), {}).get(key)
            x = x[i] if isinstance(x, tuple) else x
            if x is not None:
                v.append(x)
        out.append((np.mean(v), min(v), max(v), len(v)) if v else (np.nan,) * 3 + (0,))
    return np.array(out)


# table
print(f"{'r':>2} {'n':>6} | " + " | ".join(f"{m:>17}" for m, *_ in METHODS) + " | trained held-out")
for r in RS:
    for n in NS:
        row = []
        for m, *_ in METHODS:
            v = [data[(r, n, s)][m][0] for s in SEEDS if m in data.get((r, n, s), {})
                 and data[(r, n, s)][m][0] is not None]
            row.append(f"{np.mean(v):.3f} ± {np.std(v):.3f} ({len(v)})" if v else f"{'-':>17}")
        h = [data[(r, n, s)]["trained"] for s in SEEDS if "trained" in data.get((r, n, s), {})]
        print(f"{r:>2} {n:>6} | " + " | ".join(row) + (f" | {np.mean(h):.3f}" if h else ""))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, len(PLOT_RS), figsize=(5.4 * len(PLOT_RS) + 1, 8.4), sharey="row", sharex=True)
x = np.array(NS)
for j, r in enumerate(PLOT_RS):
    ax = axes[0, j]
    ax.axhspan(0.5, 1.05, color=SHADE, zorder=0)
    for m, _, col, ls in PLOT_METHODS:
        st = stat(r, m)
        ok = st[:, 3] > 0
        ax.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.18, lw=0, zorder=2)
        ax.plot(x[ok], st[ok, 0], color=col, lw=2.2, ls=ls, marker="o", ms=4, mec="white", zorder=3)
    ax.set_ylim(0.1, 1.02)
    ax.set_title(f"LoRA-XS r = {r}", loc="left", fontsize=11.5, color=INK)

    ax = axes[1, j]
    for key, col, ls in (("pi_ref", INK, (0, (5, 3))), ("trained", INK2, (0, (6, 2, 1, 2)))):
        st = stat(r, key)
        ok = st[:, 3] > 0
        ax.plot(x[ok], st[ok, 0], color=col, lw=1.5, ls=ls, zorder=2)
    for m, _, col, ls in METHODS[1:3]:
        st = stat(r, m, 1)
        ok = st[:, 3] > 0
        ax.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.18, lw=0, zorder=2)
        ax.plot(x[ok], st[ok, 0], color=col, lw=2.2, marker="o", ms=4, mec="white", zorder=3)
    ax.set_ylim(0.1, 0.5)
    ax.set_xlabel("Training examples n")
    for ax in axes[:, j]:
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels(["1k", "2k", "3k", "4k", "8k", "12k", "16k", "20k", "25k"], fontsize=8.5)
        ax.minorticks_off()
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
axes[0, 0].set_ylabel("Certified bound", color=INK)
axes[1, 0].set_ylabel("Held-out error", color=INK)
h = [Line2D([], [], color=c, lw=2.2, ls=ls, marker="o", ms=4, mec="white", label=l) for _, l, c, ls in PLOT_METHODS]
h += [Line2D([], [], color=INK2, lw=1.5, ls=(0, (6, 2, 1, 2)), label="Trained adapter (bottom)"),
      Line2D([], [], color=INK, lw=1.5, ls=(0, (5, 3)), label="π_ref (bottom)")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=3, frameon=False, fontsize=9.8,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(OUT, dpi=160, facecolor="white")

# Variant: bounds only, with the joint guarantee for the trained adapter (argv[3] = "bounds_joint").
if len(sys.argv) > 3 and sys.argv[3] == "bounds_joint":
    out2 = OUT.replace(".png", "_bounds_joint.png")
    fig, axes = plt.subplots(1, len(PLOT_RS), figsize=(5.4 * len(PLOT_RS) + 1, 4.9), sharey=True)
    for j, r in enumerate(PLOT_RS):
        ax = axes[j]
        ax.axhspan(0.5, 1.05, color=SHADE, zorder=0)
        for m, _, col, ls in METHODS:
            st = stat(r, m)
            ok = st[:, 3] > 0
            ax.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.18, lw=0, zorder=2)
            ax.plot(x[ok], st[ok, 0], color=col, lw=2.2, ls=ls, marker="o", ms=4, mec="white", zorder=3)
        ax.set_ylim(0.1, 1.02)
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
    h = [Line2D([], [], color=c, lw=2.2, ls=ls, marker="o", ms=4, mec="white", label=l) for _, l, c, ls in METHODS]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=2, frameon=False, fontsize=9.8,
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(out2, dpi=160, facecolor="white")
