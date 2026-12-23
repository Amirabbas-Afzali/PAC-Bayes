"""n-sweep: the behavioural code at tau = 0.05 against Lamb et al. (Llama Guard 3 1B, Aegis 2.0,
LoRA-XS r = 2, 4), optionally with the certified loss.

    python scripts/plots/plot_sweep_cert.py <model dir> <out.png> [--cert]

Top: certified bound: Lamb et al.; behavioural code (tau = 0.05; full delta). With --cert also the
bound at delta/2 that goes with a certified loss D.
Bottom: held-out error of the certified adapter, the trained adapter and pi_ref. With --cert also
the trained adapter's held-out error + D (2,000 fresh unlabelled prompts, delta/2): an upper bound
on the certified adapter's test error. Mean over 3 seeds; bands: min to max; grey band: vacuous.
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
CERT = "--cert" in sys.argv[3:]
RS = (2, 4)
NS = (1000, 2000, 3000, 4000, 8000, 12000, 16000, 20000, 24984)
SEEDS = (1, 2, 3)
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
PURPLE = "#5b3ab0"
TOP = [("lamb", "Lamb et al.", "#9a9a9a", "-"),
       ("t0.05", "Behavioural code (τ = 0.05)", "#f2a541", "-")]
BOTTOM = [("t0.05", None, "#f2a541", "-")]
if CERT:
    TOP.append(("cert", "Behavioural code (τ = 0.05), with certified loss", PURPLE, (0, (5, 2))))
    BOTTOM.append(("upper", "Test-error upper bound: trained adapter's held-out error + D (bottom)", PURPLE, "-"))
BOTTOM += [("trained", "Trained adapter (bottom)", INK2, (0, (6, 2, 1, 2))),
           ("pi_ref", "π_ref (bottom)", INK, (0, (5, 2)))]


def value(r, n, s, kind, row):
    if kind == "lamb":
        ss = f"_ss{s - 1}" if s > 1 else ""
        fs = glob.glob(f"{ROOT}/loraxs_r{r}_n_{n}{ss}_s_{s}/quantized_b_*/final_results.json")
        return min(json.load(open(f))["pac_bayes"]["bounds"]["Catoni"] for f in fs) if fs else None
    d = f"{ROOT}/sweep/loraxs_r{r}_n_{n}_e6_s_{s}"
    try:
        sel, pv = json.load(open(f"{d}/select.json")), json.load(open(f"{d}/preserve.json"))
    except FileNotFoundError:
        return None
    if kind == "est":
        return sel["certificate"]["bound" if row == 0 else "heldout_risk"]
    if kind == "trained":
        return pv["deployed"]["heldout_risk"]
    if kind == "pi_ref":
        return [x for x in json.load(open(f"{d}/trajectory.json"))["rows"] if x["epoch"] == -1][0]["heldout_risk"]
    tau = 0.05 if kind in ("cert", "upper") else float(kind[1:])
    t = [x for x in pv["results"] if x["tau"] == tau]
    if not t:  # no rounding predicted within the cap
        return None
    t = t[0]
    if kind == "cert":
        return t["B"]
    if kind == "upper":
        return pv["deployed"]["heldout_risk"] + t["D"][str(pv["m"])]["D"]
    return occam_bound(t["train_risk"], pv["n"], t["code"], 0.05) if row == 0 else t["heldout_risk"]


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, len(RS), figsize=(11.8, 8.2), sharex=True, sharey="row")
x = np.array(NS)
for i, lines in enumerate((TOP, BOTTOM)):
    for j, r in enumerate(RS):
        ax = axes[i, j]
        if i == 0:
            ax.axhspan(0.5, 1.05, color=SHADE, zorder=0)
        for kind, _, col, ls in lines:
            if i == 1 and kind == "lamb":
                continue
            st = []
            for n in NS:
                v = [y for y in (value(r, n, s, kind, i) for s in SEEDS) if y is not None]
                st.append((np.mean(v), min(v), max(v)) if v else (np.nan,) * 3)
            st = np.array(st)
            ok = ~np.isnan(st[:, 0])
            plain = kind in ("trained", "pi_ref")
            if not plain:
                ax.fill_between(x[ok], st[ok, 1], st[ok, 2], color=col, alpha=0.15, lw=0, zorder=2)
            ax.plot(x[ok], st[ok, 0], color=col, lw=1.6 if plain else 2.2, ls=ls,
                    marker=None if plain else "o", ms=4, mec="white", zorder=3)
        ax.set_ylim((0.1, 1.02) if i == 0 else (0.1, 0.7 if CERT else 0.5))
        if i == 0:
            ax.set_title(f"LoRA-XS r = {r}", loc="left", fontsize=11.5, color=INK)
        else:
            ax.set_xlabel("Training examples n")
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels(["1k", "2k", "3k", "4k", "8k", "12k", "16k", "20k", "25k"], fontsize=8.5)
        ax.minorticks_off()
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
axes[0, 0].set_ylabel("Certified bound", color=INK)
axes[1, 0].set_ylabel("Held-out error / upper bound" if CERT else "Held-out error", color=INK)
h = [Line2D([], [], color=c, lw=2.2, ls=ls, marker="o", ms=4, mec="white", label=l) for _, l, c, ls in TOP]
h += [Line2D([], [], color=c, lw=1.6 if k in ("trained", "pi_ref") else 2.2, ls=ls,
             marker=None if k in ("trained", "pi_ref") else "o", ms=4, mec="white", label=l)
      for k, l, c, ls in BOTTOM if l]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=2, frameon=False, fontsize=9.6,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig(OUT, dpi=160, facecolor="white")
