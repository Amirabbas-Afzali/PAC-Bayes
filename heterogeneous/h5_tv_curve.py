"""
Figure form of the closed-form induced TV shift (Prop. tv).

TV(pi_ref^BoN(N), Unif) = t - t^N,  t = k*/n,
    k* = max{k : k^N - (k-1)^N <= n^(N-1)}

depends only on (n, N) -- not on rewards, population, or reward scale -- and
tends to (n-1)/n as N grows. Overlaid against the empirical flip threshold from
the Pew replication and the figure Shirali et al. report on real survey data.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))

OUT = os.path.join(HERE, "results")
FLIP_OURS, FLIP_PAPER = 0.186, 0.23      # median minimal flip-TV (H6), Pew


def tv_closed(n, N):
    k = np.arange(1, n + 1, dtype=float)
    ks = k[(k ** N - (k - 1) ** N) <= float(n) ** (N - 1)].max()
    t = ks / n
    return t - t ** N


def main():
    Ns = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])
    ns = [3, 5, 8, 12]
    cols = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhspan(0, max(FLIP_OURS, FLIP_PAPER), color="grey", alpha=.12, zorder=0)
    ax.axhline(FLIP_PAPER, color="grey", ls=":", lw=1.2, zorder=1,
               label="median TV that flips a Pew ranking (0.23)")
    ax.axhline(FLIP_OURS, color="k", ls="--", lw=1.0, zorder=1,
               label="median TV that flips our populations (0.186)")

    for n, c in zip(ns, cols):
        y = [tv_closed(n, int(N)) for N in Ns]
        ax.plot(Ns, y, "-o", ms=4, color=c, label="$n=%d$" % n, zorder=3)
        ax.axhline((n - 1) / n, color=c, lw=.7, alpha=.35, zorder=1)

    ax.axvline(2, color="#E45756", lw=.9, alpha=.6, zorder=1)
    ax.annotate("$N{=}2$ already exceeds\nthe flip threshold",
                xy=(2, 0.24), xytext=(3.4, 0.085), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", lw=.9, color="k"))

    ax.set_xscale("log", base=2)
    ax.set_xlim(1.8, 70)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("$N$  (inference-time budget)")
    ax.set_ylabel("$\\mathrm{TV}(\\pi_{ref}^{BoN(N)},\\ \\pi_{ref})$")
    ax.set_title("Induced perturbation of the alternatives distribution",
                 fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=.3)
    fig.tight_layout()
    p = os.path.join(OUT, "h5_tv_curve.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)

    print("  n \\ N", "".join("%8d" % N for N in Ns))
    for n in ns:
        print("  %5d" % n, "".join("%8.3f" % tv_closed(n, int(N)) for N in Ns))
    print("\n  asymptote (n-1)/n:", {n: round((n - 1) / n, 3) for n in ns})
    print("  written ->", p)


if __name__ == "__main__":
    main()
