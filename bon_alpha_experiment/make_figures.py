"""
Figures for the one-parameter BoN selector experiment (spec section 12).

    python bon_alpha_experiment/make_figures.py

Every x-axis over budgets uses log2 ticks. Objective is Delta J = sum_u w_u
log(2 v_u), with the UNPROCESSED reference p as comparator throughout.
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
from bon_core import (alpha_score, baseline_scores, bon_distribution,      # noqa: E402
                      calibrate, group_scores, metrics)
from run_experiment import (BUDGETS, CONDITIONS, Instance, STAGE_ID,       # noqa: E402
                            initial_grid)

RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

STYLE = {"reference": ("#888888", "-", "reference (q=p)"),
         "pool": ("#8C564B", "--", "pool (cardinal oracle)"),
         "pop_alpha0": ("#4C78A8", "-", r"pop ($\alpha{=}0$)"),
         "response_nash_alpha1": ("#54A24B", "-", r"response-Nash ($\alpha{=}1$)"),
         "max_min": ("#F58518", "-", "max-min"),
         "alpha_oracle": ("#E45756", "-", r"$\alpha$ oracle (per instance)"),
         "alpha_shared": ("#B279A2", "-.", r"$\alpha$ shared (held out)")}


def load(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def _band(ax, s, method, metric="dJ"):
    g = s[(s.method == method) & (s.metric == metric)].sort_values("N")
    if not len(g):
        return
    c, ls, lab = STYLE.get(method, ("#333", "-", method))
    ax.plot(g.N, g["mean"], ls, color=c, marker="o", ms=3.5, label=lab)
    ax.fill_between(g.N, g.lo, g.hi, color=c, alpha=.18, lw=0)


def fig1_objective(summary, tag=""):
    conds = summary.condition.unique()
    fig, axes = plt.subplots(1, len(conds), figsize=(5.2 * len(conds), 4.2),
                             squeeze=False)
    for ax, cond in zip(axes[0], conds):
        s = summary[summary.condition == cond]
        for m in STYLE:
            _band(ax, s, m)
        ax.axhline(0, color="k", lw=.7, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("$N$")
        ax.set_title(cond, fontsize=10)
        ax.grid(alpha=.3)
    axes[0][0].set_ylabel(r"$\Delta J=\sum_u w_u\log(2v_u)$  (pointwise 95% CI)")
    axes[0][0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_objective_vs_N%s.png" % tag), dpi=150)
    plt.close(fig)


def fig2_type_welfare(summary):
    s = summary[summary.condition == "A_main"]
    if not len(s):
        return
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    for ax, met, ttl in zip(axes, ["v_minority", "v_bar", "v_min"],
                            ["minority win rate", "population-average win rate",
                             "worst-type win rate"]):
        for m in STYLE:
            _band(ax, s, m, met)
        ax.axhline(0.5, color="k", lw=.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("$N$")
        ax.set_title("generator A: %s" % ttl, fontsize=10)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("win rate against unprocessed $p$")
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_typeA_welfare.png"), dpi=150)
    plt.close(fig)


def fig3_worst_type(summary):
    s = summary[summary.condition == "B_main"]
    if not len(s):
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for m in STYLE:
        _band(ax, s, m, "v_min")
    ax.axhline(0.5, color="k", lw=.8, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("$N$")
    ax.set_ylabel("worst-type win rate")
    ax.set_title("generator B: worst-type welfare", fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_worst_type_B.png"), dpi=150)
    plt.close(fig)


def fig4_selected_alpha(sel, tag=""):
    if sel is None or not len(sel):
        return
    conds = sel.condition.unique()
    fig, axes = plt.subplots(1, len(conds), figsize=(5.2 * len(conds), 4.2),
                             squeeze=False)
    for ax, cond in zip(axes[0], conds):
        g = sel[(sel.condition == cond) & (sel.N > 1)]
        data = [g[g.N == N]["alpha"].values for N in BUDGETS[1:]]
        bp = ax.boxplot(data, widths=.6, patch_artist=True, showfliers=True,
                        flierprops=dict(marker=".", ms=3, alpha=.4),
                        medianprops=dict(color="k"))
        for b in bp["boxes"]:
            b.set_facecolor("#4C78A8")
            b.set_alpha(.5)
        nb = g.groupby("N")["boundary_limited"].mean()
        for i, N in enumerate(BUDGETS[1:]):
            if nb.get(N, 0) > 0:
                ax.text(i + 1, ax.get_ylim()[1], "%.0f%% bdy" % (100 * nb[N]),
                        ha="center", va="top", fontsize=6.5, color="#E45756")
        ax.set_xticklabels([str(N) for N in BUDGETS[1:]])
        ax.set_xlabel("$N$")
        ax.set_title("%s: best-found $\\alpha$" % cond, fontsize=10)
        ax.grid(alpha=.3, axis="y")
    axes[0][0].set_ylabel(r"selected $\alpha$ (smallest equivalent best)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_selected_alpha%s.png" % tag), dpi=150)
    plt.close(fig)


def fig5_objective_vs_alpha():
    """Predetermined instances 0,1,2 of each main generator at N=4,16,64."""
    grid = initial_grid()
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.4), sharex=True)
    for row, cid in enumerate((0, 1)):
        cond = CONDITIONS[cid]
        for col, N in enumerate((4, 16, 64)):
            ax = axes[row][col]
            for iid, c in zip((0, 1, 2), ["#4C78A8", "#F58518", "#54A24B"]):
                inst = Instance(cond, STAGE_ID["primary"], iid)
                y = [inst.eval_alpha(a)[0][N]["dJ"] for a in grid]
                ax.step(grid, y, where="post", color=c, lw=1.2,
                        label="instance %d" % iid)
            ax.axvline(0, color="#999", lw=.7, ls=":")
            ax.axvline(1, color="#999", lw=.7, ls=":")
            ax.set_title("%s, $N{=}%d$" % (cond["name"], N), fontsize=9.5)
            ax.grid(alpha=.3)
            if col == 0:
                ax.set_ylabel(r"$\Delta J$")
            if row == 1:
                ax.set_xlabel(r"$\alpha$")
    axes[0][0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_objective_vs_alpha.png"), dpi=150)
    plt.close(fig)


def fig6_mean_worst_tradeoff():
    """Mean and worst-type win rate across alpha, averaged over instances."""
    grid = initial_grid()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
    for ax, N in zip(axes, (16, 64)):
        for cid, c in ((0, "#4C78A8"), (1, "#E45756")):
            cond = CONDITIONS[cid]
            vb, vm = [], []
            insts = [Instance(cond, STAGE_ID["primary"], i) for i in range(40)]
            for a in grid:
                b = np.array([[x.eval_alpha(a)[0][N]["v_bar"],
                               x.eval_alpha(a)[0][N]["v_min"]] for x in insts])
                vb.append(b[:, 0].mean())
                vm.append(b[:, 1].mean())
            ax.plot(vb, vm, "-", color=c, lw=1.1, alpha=.85,
                    label="%s (path over $\\alpha$)" % cond["name"])
            ax.plot(vb[0], vm[0], "o", color=c, ms=7, mfc="white")
            j = int(np.argmin(np.abs(grid - 1.0)))
            ax.plot(vb[j], vm[j], "s", color=c, ms=6)
        ax.axhline(0.5, color="k", lw=.7, ls=":")
        ax.set_xlabel("population-average win rate (mean over 40 instances)")
        ax.set_title("$N{=}%d$   (circle $\\alpha{=}0$, square $\\alpha{=}1$)"
                     % N, fontsize=10)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("worst-type win rate (mean over instances)")
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_mean_worst_tradeoff.png"), dpi=150)
    plt.close(fig)


def fig7_conflict(sens_sum, sens_pd):
    if sens_sum is None:
        return
    s = sens_sum[(sens_sum.N == 32) & (sens_sum.metric == "v_minority")
                 & (sens_sum.method == "alpha_oracle")]
    s = s[s.condition.str.startswith("A_wmin")]
    if not len(s):
        return
    wms, as_ = [0.1, 0.2, 0.35, 0.5], [0.0, 0.4, 0.8]
    Mv = np.full((len(wms), len(as_)), np.nan)
    Mg = np.full((len(wms), len(as_)), np.nan)
    for i, wm in enumerate(wms):
        for j, a in enumerate(as_):
            nm = "A_wmin%.2f_a%.1f" % (wm, a)
            r = s[s.condition == nm]
            if len(r):
                Mv[i, j] = r["mean"].values[0]
            if sens_pd is not None:
                q = sens_pd[(sens_pd.condition == nm) & (sens_pd.N == 32)
                            & (sens_pd.metric == "dJ")
                            & (sens_pd.baseline == "response_nash_alpha1")]
                if len(q):
                    Mg[i, j] = q["mean_diff"].values[0]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    for ax, M, ttl, fmt in ((axes[0], Mv, "minority win rate, $N{=}32$", "%.3f"),
                            (axes[1], Mg,
                             r"paired $\Delta J$ gain vs $\alpha{=}1$", "%.4f")):
        im = ax.imshow(M, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(as_)), [str(a) for a in as_])
        ax.set_yticks(range(len(wms)), [str(w) for w in wms])
        ax.set_xlabel("type conflict $a$")
        ax.set_ylabel("minority weight $w_{\\min}$")
        ax.set_title(ttl, fontsize=10)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, fmt % M[i, j], ha="center", va="center",
                            fontsize=8, color="w")
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_conflict_sensitivity.png"), dpi=150)
    plt.close(fig)


def fig8_shared(shared_pd):
    if shared_pd is None or not len(shared_pd):
        return
    d = shared_pd[(shared_pd.metric == "dJ")
                  & (shared_pd.baseline.isin(["pop_alpha0",
                                              "response_nash_alpha1"]))]
    conds = d.condition.unique()
    fig, axes = plt.subplots(1, len(conds), figsize=(5.6 * len(conds), 4.2),
                             squeeze=False)
    for ax, cond in zip(axes[0], conds):
        for base, c in (("pop_alpha0", "#4C78A8"),
                        ("response_nash_alpha1", "#54A24B")):
            g = d[(d.condition == cond) & (d.baseline == base)].sort_values("N")
            if not len(g):
                continue
            ax.plot(g.N, g.mean_diff, "-o", ms=4, color=c,
                    label=r"vs %s" % STYLE[base][2])
            ax.fill_between(g.N, g.lo, g.hi, color=c, alpha=.2, lw=0)
        ax.axhline(0, color="k", lw=.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("$N$")
        ax.set_title("%s: held-out gain of shared $\\alpha$" % cond, fontsize=10)
        ax.grid(alpha=.3)
    axes[0][0].set_ylabel(r"paired test-set $\Delta J$ difference")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig8_shared_alpha_heldout.png"), dpi=150)
    plt.close(fig)


def fig9_largen(summary, sel):
    """Addition to the spec: the same objective curves at n = 32..256."""
    if summary is None or not len(summary):
        return
    for gen in ("A", "B"):
        conds = [c for c in summary.condition.unique()
                 if c.startswith("%s_largen" % gen)]
        if not conds:
            continue
        conds = sorted(conds, key=lambda c: int(c.split("largen")[1]))
        fig, axes = plt.subplots(1, len(conds), figsize=(4.3 * len(conds), 4.2),
                                 squeeze=False, sharey=True)
        for ax, cond in zip(axes[0], conds):
            s = summary[summary.condition == cond]
            for m in STYLE:
                _band(ax, s, m)
            ax.axhline(0, color="k", lw=.7, ls=":")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("$N$")
            ax.set_title("$n=%s$" % cond.split("largen")[1], fontsize=10)
            ax.grid(alpha=.3)
        axes[0][0].set_ylabel(r"$\Delta J$")
        axes[0][0].legend(fontsize=7)
        fig.suptitle("generator %s, large response sets" % gen, fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig9_largen_objective_%s.png" % gen),
                    dpi=150)
        plt.close(fig)
    fig4_selected_alpha(sel, tag="_largen")


if __name__ == "__main__":
    summary = load("summary.csv")
    sel = load("selected_alphas.csv")
    if summary is not None:
        fig1_objective(summary)
        fig2_type_welfare(summary)
        fig3_worst_type(summary)
        fig4_selected_alpha(sel)
        fig5_objective_vs_alpha()
        fig6_mean_worst_tradeoff()
        print("  main figures written")
    fig7_conflict(load("sensitivity_summary.csv"),
                  load("sensitivity_paired_differences.csv"))
    fig8_shared(load("shared_paired_differences.csv"))
    fig9_largen(load("largen_summary.csv"), load("largen_selected_alphas.csv"))
    print("  figures -> %s" % FIG)
