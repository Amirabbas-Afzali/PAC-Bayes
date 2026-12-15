"""Lamb et al.'s LoRA-GT sweep (u = 1, 2, 4 per layer; 2, 3, 4 bits; nested n) on both judges.

    python scripts/plots/plot_lamb_sweep.py <experiments/Aegis... dir> <out prefix>

<out>_curves.png: certificate vs n per (judge, u), one line per bit width, with training error,
held-out error and the zero-shot error. <out>_grid.png: the whole sweep as heatmaps: Lamb's
certificate, and how much our isotropic Gaussian code tightens it (same kl^-1 bound, same adapter).
"""
import csv
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT, OUT = sys.argv[1], sys.argv[2]
JUDGES = [("Llama-Guard-3-1B", "Llama Guard 3 1B"), ("Qwen3Guard-Gen-0.6B", "Qwen3Guard-Gen 0.6B")]
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
BITS_C = {2: "#84b9f3", 3: "#257de0", 4: "#0f4a96"}
HELD, ZS = "#f47230", "#191919"

data = {}
for key, _ in JUDGES:
    R = f"{ROOT}/{key}"
    rows = list(csv.DictReader(open(f"{R}/preference_summary.csv")))
    for r in rows:
        for k in ("n", "bits", "u_per_layer"):
            r[k] = int(r[k])
        for k in ("train_risk", "test_risk", "bound_lamb", "bound_iso", "bound_pref", "lamb_catoni"):
            r[k] = float(r[k])
        hf = glob.glob(f"{R}/{r['run']}/quantized_b_{r['bits']}_*/heldout_results.json")
        r["held"] = json.load(open(hf[0]))["zero_one"] if hf else None
    base = json.load(open(f"{R}/baseline/baseline_results.json"))
    data[key] = {"rows": rows, "zs_pool": base["pool"]["risk"], "zs_test": base["test"]["risk"]}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def style(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


NS = [100, 200, 500, 1000, 2000, 4000, 8000, 28984]
NLAB = ["100", "200", "500", "1k", "2k", "4k", "8k", "29k"]

# ---------------- Figure 1: curves ----------------
fig, axes = plt.subplots(2, 3, figsize=(15, 9.4), sharex=True, sharey=True)
for i, (key, name) in enumerate(JUDGES):
    d = data[key]
    for j, u in enumerate((1, 2, 4)):
        ax = axes[i, j]
        ax.axhspan(0.5, 1.02, color=SHADE, zorder=0)
        ax.text(45000, 1.0, "≥ 0.5: no better than guessing", ha="right", va="top",
                fontsize=8.3, color=INK2)
        ax.axhline(d["zs_pool"], color=ZS, lw=1.2, ls=(0, (5, 3)), zorder=2)
        rs = [r for r in d["rows"] if r["u_per_layer"] == u]
        ends = []
        for b in (2, 3, 4):
            rb = sorted([r for r in rs if r["bits"] == b], key=lambda r: r["n"])
            n = [r["n"] for r in rb]
            ax.plot(n, [r["lamb_catoni"] for r in rb], color=BITS_C[b], lw=2.2, marker="o", ms=5,
                    mec="white", mew=1, zorder=4)
            ax.plot(n, [r["train_risk"] for r in rb], color=BITS_C[b], lw=1, ls=(0, (1, 2)),
                    marker="o", ms=3.5, mfc="white", mec=BITS_C[b], mew=1, zorder=3)
            ends.append((rb[-1]["lamb_catoni"], b, n[-1]))
        # end labels, nudged apart so they never overlap
        ends.sort()
        ys = [e[0] for e in ends]
        for t in range(1, len(ys)):
            ys[t] = max(ys[t], ys[t - 1] + 0.035)
        for (y0, b, nx), y in zip(ends, ys):
            ax.text(nx * 1.12, y, f"{b}-bit", color=BITS_C[b], fontsize=8.5, va="center", ha="left",
                    fontweight="bold")
        # held-out error: mean over bit widths (they agree to ~0.01), with the spread as a band
        hn, hm, hlo, hhi = [], [], [], []
        for n in NS:
            v = [r["held"]["risk"] for r in rs if r["n"] == n and r["held"]]
            if v:
                hn.append(n); hm.append(np.mean(v)); hlo.append(min(v)); hhi.append(max(v))
        if hn:
            ax.fill_between(hn, hlo, hhi, color=HELD, alpha=0.18, lw=0, zorder=3)
            ax.plot(hn, hm, color=HELD, lw=2.2, marker="D", ms=4.5, mec="white", mew=0.8, zorder=5)
        ax.set_xscale("log")
        ax.set_xticks(NS); ax.set_xticklabels(NLAB)
        ax.minorticks_off()
        ax.set_xlim(80, 52000); ax.set_ylim(0, 1.02)
        style(ax)
        if i == 0:
            ax.set_title(f"u = {u} per layer  ({16 * u} coordinates)", fontsize=11.5, color=INK, pad=10)
        if j == 0:
            ax.set_ylabel(f"{name}\n\n0–1 error / certified bound", color=INK, fontsize=11)
        if i == 1:
            ax.set_xlabel("Training-set size n")
handles = [Line2D([], [], color=BITS_C[3], lw=2.2, marker="o", mec="white", label="Certificate (Catoni bound)"),
           Line2D([], [], color=BITS_C[3], lw=1, ls=(0, (1, 2)), marker="o", mfc="white", label="Training error"),
           Line2D([], [], color=HELD, lw=2.2, marker="D", mec="white", label="Held-out error"),
           Line2D([], [], color=ZS, lw=1.2, ls=(0, (5, 3)), label="Zero-shot judge π_ref")]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=4, frameon=False,
           fontsize=9.6, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT + "_curves.png", dpi=160, facecolor="white")

# ---------------- Figure 2: the sweep as heatmaps ----------------
blues = LinearSegmentedColormap.from_list("b", ["#f4f9ff", "#9dc8f7", "#257de0", "#0f3f80"])
oranges = LinearSegmentedColormap.from_list("o", ["#fff6f0", "#f9b98f", "#f47230", "#a8410b"])
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), gridspec_kw={"hspace": 0.38, "wspace": 0.08})
ylabels = [f"u = {u},  {b}-bit" for u in (1, 2, 4) for b in (2, 3, 4)]
for j, (key, name) in enumerate(JUDGES):
    rows = data[key]["rows"]
    A = np.full((9, len(NS)), np.nan)
    D = np.full((9, len(NS)), np.nan)
    for r in rows:
        i = (r["u_per_layer"] in (1, 2, 4)) and [1, 2, 4].index(r["u_per_layer"]) * 3 + r["bits"] - 2
        c = NS.index(r["n"])
        A[i, c] = r["lamb_catoni"]
        D[i, c] = r["bound_lamb"] - r["bound_iso"]
    for row, (M, cmap, vmin, vmax, fmt, title) in enumerate((
            (A, blues, 0.15, 1.0, "{:.2f}", f"{name}: Lamb's certificate"),
            (D, oranges, 0.0, 0.03, "{:+.3f}", f"{name}: how much our isotropic code tightens it"))):
        ax = axes[row, j]
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for (a, b), v in np.ndenumerate(M):
            if np.isnan(v):
                ax.text(b, a, "–", ha="center", va="center", color=INK2, fontsize=9)
                continue
            dark = (v - vmin) / (vmax - vmin) > 0.55
            best = row == 0 and v == np.nanmin(M[:, b])
            ax.text(b, a, fmt.format(v), ha="center", va="center", fontsize=8.6,
                    color="white" if dark else INK, fontweight="bold" if best else "normal")
            if best:
                ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec=HELD, lw=2.2))
        for y in (2.5, 5.5):
            ax.axhline(y, color="white", lw=3)
        ax.set_xticks(range(len(NS))); ax.set_xticklabels(NLAB)
        ax.set_yticks(range(9)); ax.set_yticklabels(ylabels if j == 0 else [], fontsize=9)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Training-set size n")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
        cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8.5, colors=INK2, length=0)
        cb.set_label("certified bound" if row == 0 else "Lamb − ours", color=INK2, fontsize=9)
fig.suptitle("The whole LoRA-GT sweep: every (u, bits, n) certificate, and what our code changes",
             x=0.05, ha="left", fontsize=13.5, color=INK, y=0.985)
fig.text(0.05, 0.01, "Top: Lamb et al.'s Catoni certificate from their pipeline; boxed = best configuration at that n. "
         "Bottom: Lamb's code vs our isotropic Gaussian cell code, both in the kl⁻¹ Occam bound (7), on the same "
         "quantised adapter; positive = ours tighter. '–': not run.", fontsize=8.5, color=INK2)
fig.savefig(OUT + "_grid.png", dpi=160, facecolor="white", bbox_inches="tight")

# ---------------- Figure 3: certificates only, n >= 500 ----------------
NS3 = [n for n in NS if n >= 500]
NLAB3 = [l for n, l in zip(NS, NLAB) if n >= 500]
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"wspace": 0.16})
for j, (key, name) in enumerate(JUDGES):
    A = np.full((9, len(NS3)), np.nan)
    for r in data[key]["rows"]:
        if r["n"] in NS3:
            A[[1, 2, 4].index(r["u_per_layer"]) * 3 + r["bits"] - 2, NS3.index(r["n"])] = r["lamb_catoni"]
    ax = axes[j]
    im = ax.imshow(A, cmap=blues, vmin=0.15, vmax=1.0, aspect="auto")
    for (a, b), v in np.ndenumerate(A):
        if np.isnan(v):
            ax.text(b, a, "–", ha="center", va="center", color=INK2, fontsize=9)
            continue
        best = v == np.nanmin(A[:, b])
        ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=9,
                color="white" if (v - 0.15) / 0.85 > 0.55 else INK, fontweight="bold" if best else "normal")
        if best:
            ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec=HELD, lw=2.2))
    for y in (2.5, 5.5):
        ax.axhline(y, color="white", lw=3)
    ax.set_xticks(range(len(NS3))); ax.set_xticklabels(NLAB3)
    ax.set_yticks(range(9)); ax.set_yticklabels(ylabels if j == 0 else [], fontsize=9.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(name, loc="left", fontsize=11.5, color=INK)
    ax.set_xlabel("Training-set size n")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.015)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8.5, colors=INK2, length=0)
    cb.set_label("certified bound", color=INK2, fontsize=9)
fig.savefig(OUT + "_grid_cert.png", dpi=160, facecolor="white", bbox_inches="tight")

# summary for the reply
for key, name in JUDGES:
    print(name, "zero-shot pool", round(data[key]["zs_pool"], 3), "test", round(data[key]["zs_test"], 3))
    for n in NS:
        rs = [r for r in data[key]["rows"] if r["n"] == n]
        if not rs:
            continue
        b = min(rs, key=lambda r: r["lamb_catoni"])
        o = min(rs, key=lambda r: r["bound_iso"])
        h = b["held"]["risk"] if b["held"] else float("nan")
        print(f"  n {n:6d}: Lamb best {b['lamb_catoni']:.3f} (u {b['u_per_layer']}, {b['bits']}-bit; train {b['train_risk']:.3f}, "
              f"held-out {h:.3f}, test {b['test_risk']:.3f}) | ours iso best {o['bound_iso']:.3f} | Lamb kl⁻¹ best "
              f"{min(r['bound_lamb'] for r in rs):.3f}")
