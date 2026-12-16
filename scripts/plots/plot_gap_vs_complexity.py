"""Generalisation gap along the training paths against KL from pi_ref and against description length.

    PYTHONPATH=src python scripts/plots/plot_gap_vs_complexity.py <trajectory dir> <out.png>

Description length = what compression bounds charge for the 4-bit single-scale adapter: the Gaussian
cell code (isotropic, as in our certificates) and Lamb-style Brotli of the packed 4-bit codes.
Panel titles: pooled Spearman with the gap, and in brackets with sqrt(x / n), the form in which the
bound uses a complexity term (fair when pooling paths with different n).
"""
import glob
import json
import math
import sys

import brotli
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from preference.single_scale import quantise

TR, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PATHS = [("loraxs_r4_n_500_e30", "LoRA-XS r = 4, n = 500", "#257de0"),
         ("loraxs_r4_n_1000_e30", "LoRA-XS r = 4, n = 1,000", "#f47230"),
         ("loraxs_r2_n_1000_e30", "LoRA-XS r = 2, n = 1,000", "#00b894"),
         ("tinylora_u4_svdr4_tied_n_500_e30", "LoRA-GT u = 4, n = 500", "#6a4ce2")]
MEASURES = [("kl", "True KL(π_ref ‖ π_w) (nats)"),
            ("iso", "Description length, Gaussian code (nats)"),
            ("brotli", "Description length, Brotli (nats)"),
            ("norm", "‖w‖")]


def brotli_nats(q):
    nib = (np.asarray(q, np.int64) + 8).astype(np.uint8)
    if len(nib) % 2:
        nib = np.append(nib, 0)
    packed = (nib[0::2] << 4 | nib[1::2]).astype(np.uint8).tobytes()
    return len(brotli.compress(packed, quality=11)) * 8 * math.log(2)


def pav(x, y):
    o = np.argsort(x, kind="stable")
    ux, inv = np.unique(x[o], return_inverse=True)
    val = np.bincount(inv, y[o]) / np.bincount(inv)
    wt = np.bincount(inv).astype(float)
    blocks = []
    for v, w in zip(val, wt):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            blocks[-1] = [(blocks[-1][0] * blocks[-1][1] + v2 * w2) / (blocks[-1][1] + w2),
                          blocks[-1][1] + w2, blocks[-1][2] + c2]
    return ux, np.concatenate([[b[0]] * b[2] for b in blocks])


def monotone_smooth(x, y, grid):
    ux, fu = pav(x, y)
    w = np.bincount(np.unique(x, return_inverse=True)[1]).astype(float)
    h = max(0.08 * (x.max() - x.min()), 1e-12)
    out = np.array([np.sum(w * fu * np.exp(-0.5 * ((ux - g) / h) ** 2)) /
                    np.sum(w * np.exp(-0.5 * ((ux - g) / h) ** 2)) for g in grid])
    return np.maximum.accumulate(out)


data = []
for key, lab, col in PATHS:
    d = glob.glob(f"{TR}/{key}*")[0]
    t = json.load(open(d + "/trajectory.json"))
    W = np.load(d + "/w.npz")
    wmap = {float(e): w for e, w in zip(W["epoch"], W["w"])}
    rows = [r for r in t["rows"] if r["epoch"] >= 1 and r["bits"] == 4]
    v = {"gap": [], "kl": [], "iso": [], "brotli": [], "norm": [], "n": []}
    for r in rows:
        q, _ = quantise(wmap[float(r["epoch"])], 4)
        v["gap"].append(r["heldout_risk"] - r["train_risk"])
        v["kl"].append(r["kl_true"])
        v["iso"].append(r["codes"]["gauss_k0"]["code_nats"])
        v["brotli"].append(brotli_nats(q))
        v["norm"].append(r["norm_w"])
        v["n"].append(r["n"])
    data.append((lab, col, {k: np.array(x, float) for k, x in v.items()}))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 4, figsize=(18, 4.9), sharey=True)
gap_all = np.concatenate([v["gap"] for _, _, v in data])
n_all = np.concatenate([v["n"] for _, _, v in data])
for ax, (m, xlab) in zip(axes, MEASURES):
    x_all = np.concatenate([v[m] for _, _, v in data])
    rho = spearmanr(gap_all, x_all)[0]
    rho_n = spearmanr(gap_all, np.sqrt(x_all / n_all))[0]
    ax.axhline(0, color=AXIS, lw=1)
    for lab, col, v in data:
        x, y = v[m], v["gap"]
        ax.scatter(x, y, s=26, color=col, alpha=0.55, edgecolor="white", lw=0.8, zorder=3, label=lab)
        if np.ptp(x) > 0:
            xs = np.linspace(x.min(), x.max(), 200)
            ax.plot(xs, monotone_smooth(x, y, xs), color=col, lw=2, zorder=4)
    ax.set_xlabel(xlab)
    ax.set_title(f"Spearman {rho:.2f}  (√(·/n): {rho_n:.2f})", loc="left", fontsize=11, color=INK)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.margins(x=0.06)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Held-out − training error")
axes[0].legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
fig.tight_layout()
fig.savefig(OUT, dpi=160, facecolor="white")
print("ok")
