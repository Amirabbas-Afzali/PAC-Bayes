"""Divergence-path figures: error and certificates against the true behavioural KL from pi_ref.

    python scripts/plots/plot_trajectory.py <trajectory dir> <out prefix>

Writes <out prefix>_u.png (one panel per path) and <out prefix>_gap.png (pooled gap vs divergence).
"""
import json, glob, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

TRAJ, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f1f1f1"
C_TRAIN, C_HELD, C_ISO, C_DIV = "#257de0", "#f47230", "#00b894", "#6a4ce2"
FRAC = 0.6
CLEAN = len(sys.argv) > 3 and sys.argv[3] == "clean"  # no headings, notes or annotations


def lowess(x, y, xs, frac=None):
    """Local linear smoother, Gaussian kernel. Bandwidth: distance to the nearest frac of the
    points, but never under 15% of the path's x-range, so empty stretches stay smooth."""
    frac = frac or FRAC
    k = max(3, int(np.ceil(frac * len(x))))
    floor = 0.15 * (x.max() - x.min())
    out = np.empty(len(xs))
    for j, x0 in enumerate(xs):
        d = np.abs(x - x0)
        h = max(np.sort(d)[k - 1] / 2, floor)
        w = np.exp(-0.5 * (d / h) ** 2)
        X = np.stack([np.ones_like(x), x - x0], 1)
        A = X.T @ (w[:, None] * X) + 1e-9 * np.eye(2)
        out[j] = np.linalg.solve(A, X.T @ (w * y))[0]
    return out


PATH_C = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]

ORDER = [("loraxs_r4_n_500", "LoRA-XS r = 4 · n = 500 · u = 1,792"),
         ("loraxs_r4_n_1000", "LoRA-XS r = 4 · n = 1,000 · u = 1,792"),
         ("loraxs_r2_n_1000", "LoRA-XS r = 2 · n = 1,000 · u = 448"),
         ("tinylora_u4", "LoRA-GT u = 4 · n = 500 · u = 64")]

paths = []
for key, title in ORDER:
    d = glob.glob(f"{TRAJ}/{key}*")[0]
    rows = json.load(open(d + "/trajectory.json"))["rows"]
    ref = [r for r in rows if r["epoch"] == -1][0]
    tr = [r for r in rows if r["epoch"] >= 1]
    g = lambda k: np.array([r[k] for r in tr])
    if CLEAN:
        title = title.rsplit(" · u =", 1)[0].replace(" · ", ", ")
    paths.append(dict(title=title, ref=ref, ep=g("epoch"), kl=g("kl_true"), train=g("train_risk"),
                      held=g("heldout_risk"), q=g("half_wFw"), norm=g("norm_w"),
                      iso=np.array([r["codes"]["gauss_k0"]["bound"] for r in tr]),
                      div=np.array([r["codes"]["gauss_k10"]["bound"] for r in tr])))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def style(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def pav(x, y):
    """Isotonic (non-decreasing) least-squares fit at the points, ties in x pooled."""
    o = np.argsort(x, kind="stable")
    xs, ys = x[o], y[o]
    ux, inv = np.unique(xs, return_inverse=True)
    val = np.bincount(inv, ys) / np.bincount(inv)
    wt = np.bincount(inv).astype(float)
    blocks = []  # [value, weight, count]
    for v, w in zip(val, wt):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            blocks[-1] = [(blocks[-1][0] * blocks[-1][1] + v2 * w2) / (blocks[-1][1] + w2),
                          blocks[-1][1] + w2, blocks[-1][2] + c2]
    fit_u = np.concatenate([[b[0]] * b[2] for b in blocks])
    return ux, fit_u


def monotone_smooth(x, y, grid):
    """Non-decreasing smooth fit: isotonic regression, then a fixed-bandwidth Gaussian
    kernel average of it (which keeps it non-decreasing)."""
    ux, fu = pav(x, y)
    w = np.bincount(np.unique(x, return_inverse=True)[1]).astype(float)
    h = 0.08 * (x.max() - x.min())
    out = np.array([np.sum(w * fu * np.exp(-0.5 * ((ux - g) / h) ** 2)) /
                    np.sum(w * np.exp(-0.5 * ((ux - g) / h) ** 2)) for g in grid])
    return np.maximum.accumulate(out)


# ---------- Figure 1: the U, one panel per path ----------
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), sharey=True)
for ax, p in zip(axes.flat, paths):
    xmax = p["kl"].max() * 1.08
    ax.axhspan(0.5, 1.04, color=SHADE, zorder=0)
    if not CLEAN: ax.text(xmax * 0.985, 0.515, "≥ 0.5: no better than guessing", ha="right", va="bottom",
            fontsize=8.5, color=INK2)
    ax.plot(p["kl"], p["iso"], lw=2, color=C_ISO, zorder=3, label="Bound (isotropic code)")
    ax.plot(p["kl"], p["div"], lw=2, ls=(0, (5, 3)), color=C_DIV, zorder=3,
            label="Bound (divergence code)")
    ax.plot(p["kl"], p["held"], lw=2, color=C_HELD, marker="o", ms=4.5, mec="white", mew=0.8,
            zorder=4, label="Held-out error")
    ax.plot(p["kl"], p["train"], lw=2, color=C_TRAIN, marker="o", ms=4.5, mec="white", mew=0.8,
            zorder=4, label="Training error")
    # pi_ref at KL = 0
    r = p["ref"]
    ax.scatter([0], [r["heldout_risk"]], s=70, marker="D", color=INK, edgecolor="white", zorder=6,
               label="π_ref")
    ax.scatter([0], [r["codes"]["gauss_k0"]["bound"]], s=70, marker="D", facecolor="white",
               edgecolor=INK, lw=1.5, zorder=6, label="π_ref bound")
    # held-out minimum
    i = int(p["held"].argmin())
    ax.scatter([p["kl"][i]], [p["held"][i]], s=170, facecolor="none", edgecolor=INK, lw=1.4, zorder=5)
    gap = p["held"][-1] - p["train"][-1]
    if not CLEAN: ax.text(0.02, 0.03, f"○ lowest held-out error {p['held'][i]:.3f} (epoch {p['ep'][i]:.0f}); "
            f"final {p['held'][-1]:.3f}\nfinal gap (held-out − train) {gap:+.3f}",
            transform=ax.transAxes, fontsize=9, color=INK, linespacing=1.5)
    ax.set_xlim(-0.03 * xmax, xmax); ax.set_ylim(0, 1.04)
    ax.set_title(p["title"], loc="left", fontsize=11, color=INK)
    style(ax)
for ax in axes[1]:
    ax.set_xlabel("True KL(π_ref ‖ π_w) (nats)" if CLEAN else "True mean KL(π_ref ‖ π_w) on calibration prompts, nats")
for ax in axes[:, 0]:
    ax.set_ylabel("0–1 error / certified bound")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.055, 1.0 if CLEAN else 0.955), ncol=6 if CLEAN else 3, frameon=False,
           fontsize=9.5, labelcolor=INK)
if not CLEAN: fig.suptitle("Moving away from π_ref: training error keeps falling, held-out error bottoms out, "
             "and the certificates do not follow the U", x=0.055, ha="left", fontsize=13,
             color=INK, y=0.985)
if not CLEAN: fig.text(0.055, 0.008,
         "Llama Guard 3 1B on Aegis 2.0; one point per epoch (1–30), 4-bit quantised adapter; cosine LR, "
         "so the last ~6 epochs barely move. δ = 0.05.\nEpoch 0 (initial adapter) omitted: it equals π_ref "
         "in behaviour (KL 0) but its nonzero initial weights cost many nats to encode.",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.94) if CLEAN else (0, 0.035, 1, 0.9))
fig.savefig(OUT + "_u.png", dpi=160, facecolor="white")

# ---------- Figure 2: generalisation gap against divergence measures, pooled ----------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), sharey=True)
gap_all = np.concatenate([p["held"] - p["train"] for p in paths])
for ax, (k, lab) in zip(axes, [("kl", "True KL(π_ref ‖ π_w) (nats)" if CLEAN else "True KL(π_ref ‖ π_w), nats"),
                               ("q", "½ wᵀF̂w (nats)" if CLEAN else "½ wᵀF̂w (Fisher quadratic), nats"),
                               ("norm", "‖w‖" if CLEAN else "‖w‖ (adapter weight norm)")]):
    x_all = np.concatenate([p[k] for p in paths])
    rho = spearmanr(gap_all, x_all)[0]
    ax.axhline(0, color=AXIS, lw=1)
    for p, c in zip(paths, PATH_C):
        x, y = p[k], p["held"] - p["train"]
        r2_free = 1 - np.sum((y - lowess(x, y, x)) ** 2) / np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - monotone_smooth(x, y, x)) ** 2) / np.sum((y - y.mean()) ** 2)
        xs = np.linspace(x.min(), x.max(), 200)
        ys = monotone_smooth(x, y, xs)
        ax.plot(xs, ys, color=c, lw=2, zorder=4)
        if not CLEAN: ax.text(xs[-1], ys[-1], f" R² {r2:.2f} ({r2_free:.2f})", color=INK, fontsize=8, va="center",
                ha="left", zorder=5)
        ax.scatter(x, y, s=26, color=c, alpha=0.55, edgecolor="white", lw=0.8, zorder=3,
                   label=p["title"])
    ax.set_xlabel(lab)
    ax.margins(x=0.12)
    ax.set_title(f"Spearman {rho:.2f}" if CLEAN else f"Spearman with gap, pooled: {rho:+.2f}", loc="left", fontsize=11, color=INK)
    style(ax)
axes[0].set_ylabel("Held-out − training error" if CLEAN else "Generalisation gap: held-out − training error")
axes[0].legend(loc="upper left", frameon=False, fontsize=8.8, labelcolor=INK)
if not CLEAN: fig.suptitle("The gap grows with true behavioural divergence; the Fisher quadratic misses it "
             "far from π_ref", x=0.045, ha="left", fontsize=13, color=INK, y=0.99)
if not CLEAN: fig.text(0.045, 0.01, "120 points: 4 training paths × epochs 1–30. Curves: best non-decreasing fit per path (isotonic regression, "
         "then Gaussian-kernel smoothed), over the path's own range.\nR² of that fit; in brackets, R² of an unconstrained "
         "local linear smoother, for comparison. A large drop means the data turn down.",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 1) if CLEAN else (0, 0.06, 1, 0.94))
fig.savefig(OUT + "_gap.png", dpi=160, facecolor="white")
print("ok")
