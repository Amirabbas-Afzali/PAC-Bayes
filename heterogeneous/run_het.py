"""
Inference-aware alignment under heterogeneous preferences.

H1  transferability   does the optimal reward transformation Phi still depend
                      only on T (InfAlign Thm. 2), or does heterogeneity make
                      it population-dependent?
H2  recipe gap        fit the InfAlign-CTRL recipe on a pooled reward model,
                      evaluate under the true population objective.
H3  majoritarian      per-type welfare under Best-of-N as N grows, for several
                      choices of selector aggregate.

Run:  .venv/Scripts/python.exe heterogeneous/run_het.py
"""

import json
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))

from core import kl, selection_policy                       # noqa: E402
from optimize import solve_unrestricted, solve_exp_tilt      # noqa: E402
from het_core import HetInstance, aggregate_selector         # noqa: E402
from het_instances import het_instance, majority_minority    # noqa: E402

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
BETAS = np.geomspace(0.006, 1.0, 14)
RESULTS = {}


def het_frontier(inst, betas=BETAS, n_restarts=12):
    """
    Three policies, all evaluated under the TRUE population objective:

      p_u  true optimum for the population
      p_s  exact optimum of the POOLED objective (pooled reward model, oracle
           Phi). Isolates the cost of heterogeneity alone: when the population
           is homogeneous the pooled objective IS the true one, so this gap
           must be exactly 0. That is the control.
      p_e  the recipe as actually practised: exp-tilt fitted on the pooled
           model. Its extra shortfall over p_s is the Phi-family gap (G3),
           which is present even without heterogeneity and must not be
           mistaken for it.
    """
    rows, warm, warms = [], [], []
    sur = inst.surrogate()
    for beta in sorted(betas, reverse=True):
        p_u, _, _ = solve_unrestricted(inst, beta, n_restarts,
                                       seed_policies=warm)
        warm = [p_u]
        p_s, _, _ = solve_unrestricted(sur, beta, n_restarts,
                                       seed_policies=warms)
        warms = [p_s]
        p_e, _, t_r = solve_exp_tilt(sur, beta)
        rows.append(dict(beta=float(beta),
                         kl_u=kl(p_u, inst.p_ref), win_u=inst.win_rate(p_u),
                         kl_s=kl(p_s, inst.p_ref), win_s=inst.win_rate(p_s),
                         kl_e=kl(p_e, inst.p_ref), win_e=inst.win_rate(p_e),
                         t_recipe=float(t_r)))
    return rows


def matched_kl_delta(rows, key="s"):
    ka = np.array([r["kl_u"] for r in rows])
    fa = np.array([r["win_u"] for r in rows])
    kb = np.array([r["kl_" + key] for r in rows])
    fb = np.array([r["win_" + key] for r in rows])
    o = np.argsort(ka)
    ka, fa = ka[o], fa[o]
    lo, hi = max(ka.min(), kb.min()), min(ka.max(), kb.max())
    m = (kb >= lo) & (kb <= hi)
    if m.sum() == 0:
        return 0.0
    return float(np.max(np.interp(kb[m], ka, fa) - fb[m]))


# --------------------------------------------------------------------------
# H1
# --------------------------------------------------------------------------

def h1_transferability():
    print("\n" + "=" * 74)
    print("H1  DOES Phi STILL TRANSFER?   (InfAlign Thm. 2 under heterogeneity)")
    print("=" * 74)
    print("""
  Thm. 2: for a calibrated procedure the win-rate/KL tradeoff is independent of
  r and pi_ref, so the optimal Phi depends only on T and can be tuned on a toy
  model. Test: recover R* = beta*log(pi*/pi_ref) and plot it against the
  calibrated pooled reward C_bar -- the x-axis a practitioner would use. If
  Thm. 2 holds the curves collapse onto one universal Phi.
""")
    beta, N = 0.08, 8
    grid = np.linspace(0.15, 0.85, 25)
    curves, spreads = {}, {}
    for lab, rho, ss in (("homogeneous (rho=1)", 1.0, 0.0),
                         ("mild (rho=0.7)", 0.7, 0.4),
                         ("strong (rho=0.2)", 0.2, 0.8)):
        C = []
        for seed in range(12):
            inst = het_instance(n=14, U=3, rho=rho, scale_spread=ss,
                                N=N, seed=seed)
            p, _, _ = solve_unrestricted(inst, beta, 24)
            R = beta * np.log(p / inst.p_ref)
            R -= inst.p_ref @ R                       # canonical centring
            o = np.argsort(inst.C_bar)
            C.append(np.interp(grid, inst.C_bar[o], R[o]))
        C = np.array(C)
        # scale-free spread: sd across populations / mean curve amplitude
        amp = np.mean(np.ptp(C, axis=1))
        curves[lab] = C
        spreads[lab] = float(np.mean(np.std(C, axis=0)) / amp)
        print("  %-22s  relative spread across populations = %.3f"
              % (lab, spreads[lab]))
    RESULTS["H1"] = spreads

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
    for ax, (lab, C) in zip(axes, curves.items()):
        for row in C:
            ax.plot(grid, row, lw=1, alpha=.75)
        ax.set_title("%s\nrel. spread %.3f" % (lab, spreads[lab]), fontsize=10)
        ax.set_xlabel("$C_{\\bar r,\\pi_{ref}}$  (pooled calibrated reward)")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("recovered $R^*$ (centred)")
    fig.suptitle("Does one universal $\\Phi$ still exist?  "
                 "(each line = one population, N=8)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "h1_spread_SUPERSEDED.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# H2
# --------------------------------------------------------------------------

def h2_recipe_gap():
    print("\n" + "=" * 74)
    print("H2  RECIPE GAP -- pooled reward model + InfAlign-CTRL vs the truth")
    print("=" * 74)
    print("""
  d_het   true optimum  -  exact optimum of the pooled objective  (heterogeneity)
  d_tot   true optimum  -  exp-tilt recipe on the pooled model    (total)
  d_het must be ~0 at rho = 1; d_tot - d_het is the Phi-family gap.
""")
    print("  %5s %6s %6s %10s %10s %8s"
          % ("N", "rho", "scale", "d_het", "d_tot", "disagr"))
    table, seeds = {}, list(range(8))
    for N in (1, 4, 16):
        for rho in (1.0, 0.7, 0.4, 0.1):
            for ss in (0.0, 0.8):
                d, dt, dg = [], [], []
                for seed in seeds:
                    inst = het_instance(n=12, U=3, rho=rho, scale_spread=ss,
                                        N=N, seed=seed)
                    rows = het_frontier(inst)
                    d.append(matched_kl_delta(rows, "s"))
                    dt.append(matched_kl_delta(rows, "e"))
                    dg.append(inst.disagreement())
                table[(N, rho, ss)] = dict(mean=float(np.mean(d)),
                                           sem=float(np.std(d, ddof=1)
                                                     / np.sqrt(len(d))),
                                           total=float(np.mean(dt)),
                                           disagree=float(np.mean(dg)))
                print("  %5d %6.2f %6.1f %10.4f %10.4f %8.3f"
                      % (N, rho, ss, np.mean(d), np.mean(dt), np.mean(dg)))
    RESULTS["H2"] = dict(("%s|%s|%s" % k, v) for k, v in table.items())

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    rhos = [1.0, 0.7, 0.4, 0.1]
    for N in (1, 4, 16):
        for ss, mk in ((0.0, "-o"), (0.8, "--s")):
            y = [table[(N, r, ss)]["mean"] for r in rhos]
            e = [table[(N, r, ss)]["sem"] for r in rhos]
            ax.errorbar([1 - r for r in rhos], y, yerr=e, fmt=mk, capsize=3,
                        label="N=%d, scale spread %.1f" % (N, ss))
    ax.set_xlabel("type disagreement  $1-\\rho$")
    ax.set_ylabel("heterogeneity gap at matched KL")
    ax.set_title("Cost of aligning a heterogeneous population\n"
                 "with a pooled reward model + InfAlign-CTRL")
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "h2_recipe_gap.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# H3
# --------------------------------------------------------------------------

def h3_majoritarian():
    print("\n" + "=" * 74)
    print("H3  IS INFERENCE-TIME COMPUTE A MAJORITARIAN FORCE?")
    print("=" * 74)
    print("""
  No training at all: take pi_ref, apply Best-of-N with the deployed selector,
  and ask how each type fares. Statistic is the win rate of pi_ref^BoN against
  plain pi_ref under that type's own reward. 0.5 = neutral, < 0.5 = the
  inference-time procedure actively hurt this type.
""")
    Ns = [1, 2, 4, 8, 16, 32, 64]
    rules = ["mean", "calibrated", "maxmin", "nash"]
    seeds = list(range(60))
    out = {}
    print("  %11s %5s %10s %10s %10s"
          % ("selector", "N", "majority", "minority", "utilitarian"))
    for rule in rules:
        for N in Ns:
            maj, mino, util = [], [], []
            for seed in seeds:
                inst = majority_minority(n=14, w_min=0.2, anti=0.8, N=N,
                                         seed=seed, selector=rule)
                piT = selection_policy(inst.p_ref, inst.gid, inst.m_sel,
                                       N, inst.kind)
                wr = np.array([piT @ inst.M_u[u] @ inst.p_ref
                               for u in range(inst.U)])
                maj.append(wr[0]); mino.append(wr[1])
                util.append(float(inst.w @ wr))
            out[(rule, N)] = dict(maj=float(np.mean(maj)),
                                  mino=float(np.mean(mino)),
                                  mino_sem=float(np.std(mino, ddof=1)
                                                 / np.sqrt(len(mino))),
                                  util=float(np.mean(util)))
            print("  %11s %5d %10.4f %10.4f %10.4f"
                  % (rule, N, np.mean(maj), np.mean(mino), np.mean(util)))
        print()
    RESULTS["H3"] = dict(("%s|%s" % k, v) for k, v in out.items())

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for rule in rules:
        axes[0].plot(Ns, [out[(rule, N)]["mino"] for N in Ns], "-o", ms=4,
                     label=rule)
        axes[1].plot(Ns, [out[(rule, N)]["util"] for N in Ns], "-o", ms=4,
                     label=rule)
    for ax, ttl in zip(axes, ["minority type (20% of population)",
                              "utilitarian average"]):
        ax.axhline(0.5, color="k", lw=.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N  (inference-time compute)")
        ax.set_ylabel("win rate of $\\pi_{ref}^{BoN}$ vs $\\pi_{ref}$")
        ax.set_title(ttl, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    fig.suptitle("Who benefits from Best-of-N?  (selector = aggregation rule)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "h3_majoritarian.png"), dpi=150)
    plt.close(fig)

    print("  sweeping minority size and anticorrelation (selector = mean, N=32)")
    print("  %8s %8s %12s %8s" % ("w_min", "anti", "minority WR", "sem"))
    gseeds = list(range(120))
    grid = {}
    for w_min in (0.1, 0.2, 0.35, 0.5):
        for anti in (0.0, 0.4, 0.8):
            v = []
            for seed in gseeds:
                inst = majority_minority(n=14, w_min=w_min, anti=anti, N=32,
                                         seed=seed, selector="mean")
                piT = selection_policy(inst.p_ref, inst.gid, inst.m_sel,
                                       32, inst.kind)
                v.append(piT @ inst.M_u[1] @ inst.p_ref)
            v = np.array(v)
            sem = float(v.std(ddof=1) / np.sqrt(len(v)))
            grid[(w_min, anti)] = dict(mean=float(v.mean()), sem=sem)
            print("  %8.2f %8.1f %12.4f %8.4f" % (w_min, anti, v.mean(), sem)) 
    RESULTS["H3_grid"] = dict(("%s|%s" % k, v) for k, v in grid.items())


if __name__ == "__main__":
    t0 = time.time()
    h1_transferability()
    h2_recipe_gap()
    h3_majoritarian()
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    print("\ndone in %.1fs -> %s" % (time.time() - t0, OUT))
