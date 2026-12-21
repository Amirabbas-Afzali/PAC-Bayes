"""Two-stage vs three-stage chain-rule certificates on Lamb's small datasets (Egida, OpenAI
Moderation; whole pool, test-split held-out), with calibration prompts borrowed from Aegis or
BeaverTails (Llama Guard 3 1B, seed 1): certified bound against held-out error along each code's
trade-off curve (points, and a U-shaped quadratic least-squares fit whose bottom is kept at the data), per dataset (rows) and adapter / n
(columns). Dashed: trained adapter; dotted: pi_ref; grey band: vacuous.

    python scripts/plots/plot_chain3.py <experiments dir> <out.png>
"""
import json
import glob
import sys

import matplotlib.pyplot as plt
import numpy as np

E, OUT = sys.argv[1], sys.argv[2]
ROWS = [("Egida", "Egida"), ("openai-moderation-api-evaluation", "OpenAI Moderation")]
COLS = [("lora_r1", "aegis", "LoRA r = 1", "Aegis"), ("lora_r1", "beavertails", "LoRA r = 1", "BeaverTails"),
        ("vera_r256", "aegis", "VeRA r = 256", "Aegis"), ("vera_r256", "beavertails", "VeRA r = 256", "BeaverTails")]
TWO, THREE, INK, SHADE = "#f2a541", "#5b3ab0", "#191919", "#ececec"


def u_fit(x, y):
    """Quadratic least squares in vertex form k (x - x0)^2 + y0, with k >= 0 and the bottom y0 no
    lower than the lowest point minus 0.02, so the U never dips below the data it fits."""
    from scipy.optimize import least_squares
    c = np.polyfit(x, y, 2)
    k0 = max(c[0], 1.0)
    x00 = -c[1] / (2 * c[0]) if c[0] > 0 else x[np.argmin(y)]
    lo = y.min() - 0.02
    r = least_squares(lambda t: t[0] * (x - t[1]) ** 2 + t[2] - y,
                      [k0, float(np.clip(x00, x.min(), x.max())), max(np.polyval(c, x00), lo)],
                      bounds=([0, x.min() - 1, lo], [np.inf, x.max() + 1, np.inf]))
    k, x0, y0 = r.x
    return lambda t: k * (t - x0) ** 2 + y0


def curve(ax, d, col, mk, label):
    fr = sorted([p for p in d["points"] if "heldout_risk" in p], key=lambda p: p["dis_cal"])
    if fr:  # points, plus a quadratic least-squares fit of the bound on held-out error
        x = np.array([p["heldout_risk"] for p in fr])
        y = np.array([min(p["B"], 1) for p in fr])
        ax.scatter(x, y, color=col, marker=mk, s=18, alpha=0.55, lw=0)
        if len(fr) >= 3 and np.ptp(x) > 0:
            xs = np.linspace(x.min(), x.max(), 400)
            ax.plot(xs, u_fit(x, y)(xs), color=col, lw=2.2, label=label)
        else:
            ax.plot([], [], color=col, lw=2.2, label=label)
    else:  # no frontier evaluation: the tau picks only
        pts = {(r["heldout_risk"], r["B"]) for r in d["results"] if "B" in r}
        ax.scatter([h for h, _ in pts], [b for _, b in pts], color=col, marker=mk, s=30)
        ax.plot([], [], color=col, lw=2.2, label=label)


fig, axes = plt.subplots(2, 4, figsize=(17, 7.8), sharey=True)
for i, (ds, dl) in enumerate(ROWS):
    for j, (tag, cal, an, cl) in enumerate(COLS):
        ax = axes[i, j]
        run = glob.glob(f"{E}/{ds}/Llama-Guard-3-1B/small/{tag}_n_*_e6_s_1")[0]
        curve(ax, json.load(open(f"{run}/chain_certify_cal_{cal}.json")), TWO, "o", "Two-stage code (B, then A)")
        d3 = json.load(open(f"{run}/chain3_certify_cal_{cal}.json"))
        curve(ax, d3, THREE, "s", "Three-stage code (B, A, then B again)")
        ref = [x for x in json.load(open(f"{run}/trajectory.json"))["rows"] if x["epoch"] == -1][0]
        ax.axvline(d3["trained"]["heldout_risk"], color=INK, ls="--", lw=1.2,
                   label="Trained adapter, held-out error")
        ax.axvline(ref["heldout_risk"], color=INK, ls=":", lw=1.2, label="π_ref, held-out error")
        ax.axhspan(0.5, 1.04, color=SHADE, zorder=0)
        ax.set_ylim(0.2, 1.04)
        ax.set_title(f"Llama Guard 3 1B · {dl} · {an}\ncalibration prompts from {cl} · n = {d3['n']:,}",
                     loc="left", fontsize=9.5, color=INK)
        ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 1:
            ax.set_xlabel("Held-out error (test split)")
    axes[i, 0].set_ylabel("Certified bound")
h, l = axes[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT, dpi=150)
