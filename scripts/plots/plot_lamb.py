"""Lamb et al.'s certificate across n for one setting (Llama Guard 3 1B, Aegis 2.0, LoRA-XS r = 8):
the Catoni bound at each quantisation bit-width, against the trained adapter's training and test
error and pi_ref's test error. Mean and range over 3 seeds; grey band: vacuous (>= 0.5).

    python scripts/plots/plot_lamb.py <experiments dir> <out.png>
"""
import glob
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

E, OUT = sys.argv[1], sys.argv[2]
RUN = f"{E}/Aegis-AI-Content-Safety-Dataset-2.0/Llama-Guard-3-1B"
TAG = "loraxs_r8"
NS = [1000, 2000, 3000, 4000, 8000, 12000, 16000, 20000, 24984]
BITS = [(2, "#2d1b69"), (3, "#5b3ab0"), (4, "#a48ce0")]
INK, INK2, SHADE = "#191919", "#666666", "#ececec"


def stats(vals):
    v = [np.array(x, float) for x in vals]
    return (np.array([x.mean() for x in v]), np.array([x.min() for x in v]), np.array([x.max() for x in v]))


bound = {b: [] for b, _ in BITS}
train, test = [], []
for n in NS:
    runs = glob.glob(f"{RUN}/{TAG}_n_{n}_*s_[123]")
    for b, _ in BITS:
        bound[b].append([json.load(open(f"{d}/quantized_b_{b}_gs_tensor/final_results.json"))
                         ["pac_bayes"]["bounds"]["Catoni"] for d in runs])
    r4 = [json.load(open(f"{d}/quantized_b_4_gs_tensor/final_results.json")) for d in runs]
    train.append([r["unquantised"]["train_risk"] for r in r4])
    test.append([r["unquantised"]["test_risk"] for r in r4])
ref = json.load(open(f"{RUN}/baseline/baseline_results.json"))["test"]["risk"]

fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.axhspan(0.5, 1.03, color=SHADE, zorder=0)
ax.text(NS[0] * 1.03, 0.975, "vacuous", fontsize=9, color=INK2, va="top")
for b, col in BITS:
    m, lo, hi = stats(bound[b])
    ax.fill_between(NS, lo, hi, color=col, alpha=0.15, lw=0)
    ax.plot(NS, m, color=col, lw=2, marker="o", ms=4, label=f"Lamb et al. bound, {b}-bit")
for vals, ls, lab in ((test, "-", "Trained adapter, test error"), (train, "--", "Trained adapter, training error")):
    m, lo, hi = stats(vals)
    ax.fill_between(NS, lo, hi, color=INK2, alpha=0.12, lw=0)
    ax.plot(NS, m, color=INK2, lw=1.6, ls=ls, label=lab)
ax.axhline(ref, color=INK, ls=":", lw=1.3, label="π_ref, test error")
ax.set_xscale("log")
ax.set_xticks(NS[:5] + [12000, 24984], ["1k", "2k", "3k", "4k", "8k", "12k", "25k"])
ax.minorticks_off()
ax.set_ylim(0, 1.03)
ax.set_xlabel("Training examples n")
ax.set_ylabel("Error / certified bound")
ax.set_title("Llama Guard 3 1B · Aegis 2.0 · LoRA-XS r = 8", loc="left", fontsize=11, color=INK)
ax.grid(alpha=0.25)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
fig.savefig(OUT, dpi=170, bbox_inches="tight")
