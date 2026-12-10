"""
H4: the social-choice rule implemented by inference-aware alignment depends on
the inference-time budget N.

Shirali et al. Def. 4.1 -- Normalized Borda Count, alternatives drawn from D:

    NBC_D(y) = E_{z~D} E_u [ 1{y > z | u} ]

Their Sec. 4.3 shows NBC is sensitive to D, and that this is not a finite-sample
artifact: a 0.2 TV shift in D flips rankings on real Pew data.

Under an inference-time procedure the relevant alternatives distribution is not
pi_ref but pi_ref^T. So the induced aggregation rule is

    c_N(y) = sum_u w_u C_{r_u, pi_ref^BoN(N)}(y) = NBC_{pi_ref^BoN(N)}(y)

and N -- a latency/cost knob -- moves D. This script asks how often that
changes the outcome.

Reference points:
  N = 1  recovers plain NBC (what DPO/IPO target)
  avg reward ranking is the paper's pi* target, invariant to N by definition
"""

import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))

from core import win_matrix, selection_policy, group_ids   # noqa: E402
from het_instances import het_instance                     # noqa: E402

OUT = os.path.join(HERE, "results")
NS = [1, 2, 4, 8, 16, 32, 64]


def nbc_under_bon(R, w, p_ref, rhat, N):
    """NBC with alternatives drawn from pi_ref^BoN(N) instead of pi_ref."""
    gid, m = group_ids(rhat)
    D = selection_policy(p_ref, gid, m, N, "bon")
    M = np.stack([win_matrix(R[:, u]) for u in range(R.shape[1])])
    return np.einsum("u,uij,j->i", w, M, D)


# --------------------------------------------------------------------------
# 1. the paper's own mediocrity-promotion example (Sec. 4.3)
# --------------------------------------------------------------------------

def main():
    print("=" * 74)
    print("H4a  Shirali et al. Sec. 4.3 mediocrity example, now with Best-of-N")
    print("=" * 74)

    labels = ["short", "med", "long"]
    R = np.array([[0.0, 4.0, 0.0],      # short : A=0, B=4, C=0
                  [1.0, 1.0, 1.0],      # med   : A=1, B=1, C=1
                  [4.0, 0.0, 0.0]])     # long  : A=4, B=0, C=0
    w = np.ones(3) / 3
    p_ref = np.ones(3) / 3
    rbar = R @ w
    print("\n  avg reward      : %s   -> pi* ranks %s"
          % (np.round(rbar, 3), " > ".join(np.array(labels)[np.argsort(-rbar)])))

    print("\n  %5s  %-28s  %s" % ("N", "NBC(short, med, long)", "NBC ranking"))
    res_a = {}
    for N in NS:
        c = nbc_under_bon(R, w, p_ref, rbar, N)
        order = " > ".join(np.array(labels)[np.argsort(-c)])
        res_a[N] = dict(nbc=[float(v) for v in c], order=order)
        print("  %5d  %-28s  %s" % (N, np.round(c, 4), order))

    print("\n  N=1 reproduces the paper: NBC(short)=NBC(long) < NBC(med),")
    print("  i.e. DPO/IPO promote the mediocre option no type strongly wants.")

    # --------------------------------------------------------------------------
    # 2. how often does N alone flip the top choice?
    # --------------------------------------------------------------------------

    print("\n" + "=" * 74)
    print("H4b  How often does the inference budget alone change the winner?")
    print("=" * 74)
    print("""
      Random 3-type populations. For each, compare the NBC top choice at N=1
      (plain DPO/IPO target) against N=8, 32, 64. Also report agreement with the
      avg-reward (pi*) top choice, which does not depend on N.
    """)

    flips, agree = {N: [] for N in NS}, {N: [] for N in NS}
    tau = {N: [] for N in NS}
    SEEDS = 400
    for seed in range(SEEDS):
        inst = het_instance(n=8, U=3, rho=0.2, scale_spread=0.8, N=1, seed=seed)
        R_, w_, p_ = inst.R, inst.w, inst.p_ref
        base = nbc_under_bon(R_, w_, p_, inst.rbar, 1)
        top1 = int(np.argmax(base))
        topstar = int(np.argmax(inst.rbar))
        for N in NS:
            c = nbc_under_bon(R_, w_, p_, inst.rbar, N)
            flips[N].append(int(np.argmax(c) != top1))
            agree[N].append(int(np.argmax(c) == topstar))
            # rank correlation with the N=1 ranking
            a, b = np.argsort(np.argsort(-base)), np.argsort(np.argsort(-c))
            tau[N].append(float(np.corrcoef(a, b)[0, 1]))

    print("  %5s %14s %16s %14s" % ("N", "top flipped", "agrees with pi*",
                                    "rank corr vs N=1"))
    res_b = {}
    for N in NS:
        f, g, t = np.mean(flips[N]), np.mean(agree[N]), np.mean(tau[N])
        res_b[N] = dict(flip=float(f), agree_star=float(g), tau=float(t))
        print("  %5d %13.1f%% %15.1f%% %14.3f" % (N, 100 * f, 100 * g, t))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    axes[0].plot(NS, [100 * res_b[N]["flip"] for N in NS], "-o", color="#E45756")
    axes[0].set_ylabel("% populations with "
                       "$\\arg\\max c_N \\neq \\arg\\max c_1$")
    axes[0].set_title("Drift from the $N{=}1$ rule (DPO/IPO target)",
                      fontsize=10)
    axes[1].plot(NS, [100 * res_b[N]["agree_star"] for N in NS], "-o",
                 color="#4C78A8")
    axes[1].set_ylabel("% populations with "
                       "$\\arg\\max c_N = \\arg\\max \\bar{r}$")
    axes[1].set_title("Agreement with the $\\pi^*$ ranking", fontsize=10)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N  (inference-time budget)")
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "h4_borda_drift.png"), dpi=150)
    plt.close(fig)

    f = os.path.join(OUT, "summary.json")
    S = json.load(open(f)) if os.path.exists(f) else {}
    S["H4a_mediocrity"] = res_a
    S["H4b_drift"] = res_b
    json.dump(S, open(f, "w"), indent=2, default=float)
    print("\nwritten -> %s" % OUT)


if __name__ == "__main__":
    main()
