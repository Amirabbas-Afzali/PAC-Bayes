"""
Figures for the shifted-alpha frontier experiment (spec section 9).

    python shifted_alpha_experiment/figures_shifted.py

Attainable points are drawn as markers and steps. Nothing is convexified: a
straight line between two deterministic selector outcomes is not generally
attainable, and randomised policies are not part of this experiment.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from shifted_core import BUDGETS, TAUS                                  # noqa: E402

RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
ORIG, EXP = "#4C78A8", "#E45756"
SHOW_IDS = [0, 1, 2]          # declared before looking at any gains


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    return pd.read_csv(p)


def fig1_representative():
    c = load("all_candidates.csv.gz")
    if c is None:
        return
    fig, axes = plt.subplots(2, 6, figsize=(21, 7.4))
    for r, setting in enumerate(("A", "B")):
        col = 0
        for N in (16, 64):
            for iid in SHOW_IDS:
                ax = axes[r][col]
                col += 1
                g = c[(c.setting == setting) & (c.instance_id == iid)
                      & (c.N == N)]
                for fam, key, colr in (("original", "on_original_frontier", ORIG),
                                       ("expanded", "on_expanded_frontier", EXP)):
                    f = g[g[key]].sort_values("M")
                    if not len(f):
                        continue
                    ax.step(f.M, f.L, where="post", color=colr, lw=1.2,
                            alpha=.85)
                    ax.plot(f.M, f.L, "o", color=colr, ms=3.5,
                            label="%s (%d pts)" % (fam, len(f)))
                ax.set_title("%s, instance %d, $N{=}%d$" % (setting, iid, N),
                             fontsize=9)
                ax.grid(alpha=.3)
                if col == 1:
                    ax.set_ylabel("worst-type win rate $L$")
                ax.set_xlabel("mean win rate $M$")
        axes[r][0].legend(fontsize=7)
    fig.suptitle("Per-instance attainable frontiers, original vs expanded "
                 "(steps, not convexified)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_representative_frontiers.png"), dpi=140)
    plt.close(fig)


def fig2_gain_vs_threshold():
    a = load("aggregate_frontier_results.csv")
    if a is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0), sharex=True)
    for r, setting in enumerate(("A", "B")):
        g0 = a[a.setting == setting]
        ax = axes[r][0]
        for N, c in zip([4, 16, 64], ["#4C78A8", "#54A24B", "#E45756"]):
            g = g0[g0.N == N].sort_values("tau")
            ax.plot(g.tau, g.mean_gain, "-", color=c, lw=1.3, label="$N=%d$" % N)
            ax.fill_between(g.tau, g.lo, g.hi, color=c, alpha=.2, lw=0)
        ax.axhline(0, color="k", lw=.8, ls=":")
        ax.set_ylabel("mean paired $\\Delta F_N(\\tau)$")
        ax.set_title("setting %s: frontier gain at matched protection"
                     % setting, fontsize=10)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)

        ax = axes[r][1]
        for N, c in zip([4, 16, 64], ["#4C78A8", "#54A24B", "#E45756"]):
            g = g0[g0.N == N].sort_values("tau")
            ax.plot(g.tau, g.frac_feasible_expanded, "-", color=c, lw=1.3,
                    label="expanded, $N=%d$" % N)
            ax.plot(g.tau, g.frac_feasible_original, "--", color=c, lw=1.0,
                    alpha=.7)
        ax.set_ylabel("fraction of instances feasible")
        ax.set_title("setting %s: feasibility (dashed = original)" % setting,
                     fontsize=10)
        ax.grid(alpha=.3)
        ax.legend(fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel(r"protection threshold $\tau$ on worst-type win rate")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_gain_vs_threshold.png"), dpi=150)
    plt.close(fig)


def fig3_selected_parameters():
    t = load("instance_threshold_results.csv.gz")
    s = load("shared_selected_parameters.csv")
    if t is None:
        return
    t = t[(t.family == "expanded") & t.feasible]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0), sharex=True)
    for r, setting in enumerate(("A", "B")):
        g = t[(t.setting == setting) & (t.N == 16)]
        for ci, (col, lab) in enumerate((("alpha", r"selected $\alpha$"),
                                         ("offset", r"selected offset $\delta$"))):
            ax = axes[r][ci]
            q = g.groupby("tau")[col].quantile([.25, .5, .75]).unstack()
            if len(q):
                ax.fill_between(q.index, q[.25], q[.75], color=EXP, alpha=.22,
                                lw=0, label="per-instance IQR")
                ax.plot(q.index, q[.5], "-", color=EXP, lw=1.4,
                        label="per-instance median")
            if s is not None:
                h = s[(s.setting == setting) & (s.N == 16)
                      & (s.family == "expanded") & s.feasible_train]
                ax.plot(h.tau, h[col], "o", color="k", ms=2.6,
                        label="shared (training-selected)")
            if col == "offset":
                ax.set_yscale("symlog", linthresh=1e-3)
            ax.set_ylabel(lab)
            ax.set_title("setting %s, $N{=}16$" % setting, fontsize=10)
            ax.grid(alpha=.3)
            ax.legend(fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel(r"protection threshold $\tau$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_selected_parameters.png"), dpi=150)
    plt.close(fig)


def fig4_heldout():
    s = load("shared_selected_parameters.csv")
    if s is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0), sharex=True)
    for r, setting in enumerate(("A", "B")):
        for ci, N in enumerate((16, 64)):
            ax = axes[r][ci]
            for fam, c in (("original", ORIG), ("expanded", EXP)):
                g = s[(s.setting == setting) & (s.N == N)
                      & (s.family == fam) & s.feasible_train].sort_values("tau")
                if not len(g):
                    continue
                ax.plot(g.tau, g.test_M, "-", color=c, lw=1.4,
                        label="%s: test mean $M$" % fam)
                ax.fill_between(g.tau, g.test_M_lo, g.test_M_hi, color=c,
                                alpha=.2, lw=0)
                ax.plot(g.tau, g.test_L, "--", color=c, lw=1.0, alpha=.8,
                        label="%s: test mean $L$" % fam)
            ax.plot([0, 1], [0, 1], color="#999", lw=.8, ls=":")
            ax.set_title("setting %s, $N{=}%d$ (held-out)" % (setting, N),
                         fontsize=10)
            ax.grid(alpha=.3)
            ax.legend(fontsize=7)
            if ci == 0:
                ax.set_ylabel("achieved test welfare")
    for ax in axes[1]:
        ax.set_xlabel(r"training protection threshold $\tau$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_heldout_tradeoffs.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig1_representative()
    fig2_gain_vs_threshold()
    fig3_selected_parameters()
    fig4_heldout()
    print("  figures -> %s" % FIG)
