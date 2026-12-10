"""
H1 (revised): a direct operational test of InfAlign Theorem 2.

Thm. 2 says that for a calibrated procedure the win-rate/KL tradeoff of the
aligned policy is independent of r and pi_ref. That is what licenses the
paper's workflow: tune the reward transformation Phi on a small simulable
model, then deploy it on the real one.

Testing it by asking "is R* a function of C_bar?" is meaningless in a finite
space -- C_bar is injective there, so ANY reward is a function of it. The
meaningful test is the transfer itself:

    fit Phi on population A  ->  apply it to population B
    -> how much win rate does B lose against its OWN optimum, at matched KL?

Under Thm. 2 the loss is zero. Under heterogeneity it should not be, because
the objective depends on the type profile rather than on any single reward's
calibration.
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

from core import kl                                    # noqa: E402
from optimize import solve_unrestricted                # noqa: E402
from het_instances import het_instance                 # noqa: E402

OUT = os.path.join(HERE, "results")
BETAS = np.geomspace(0.01, 0.8, 10)
N, NPOP, NRES = 8, 8, 16


def phi_from(inst, p, beta):
    """Recover Phi implied by policy p, as points on the C_bar axis."""
    R = beta * np.log(p / inst.p_ref)
    R -= inst.p_ref @ R
    o = np.argsort(inst.C_bar)
    return inst.C_bar[o], R[o]


def apply_phi(inst, xs, ys, beta):
    """pi ∝ pi_ref exp(Phi(C_bar)/beta), Phi given by interpolation."""
    R = np.interp(inst.C_bar, xs, ys)
    th = np.log(inst.p_ref) + R / beta
    th -= th.max()
    e = np.exp(th)
    return e / e.sum()


def frontier_pair(target, donor_phis):
    """(KL, win) for the target's own optimum and for each transferred Phi."""
    own, trans = [], {k: [] for k in donor_phis}
    warm = []
    for beta in sorted(BETAS, reverse=True):
        p, _, _ = solve_unrestricted(target, beta, NRES, seed_policies=warm)
        warm = [p]
        own.append((kl(p, target.p_ref), target.win_rate(p)))
        for k, phis in donor_phis.items():
            xs, ys = phis[beta]
            q = apply_phi(target, xs, ys, beta)
            trans[k].append((kl(q, target.p_ref), target.win_rate(q)))
    return np.array(own), {k: np.array(v) for k, v in trans.items()}


def matched(own, other):
    ka, fa = own[:, 0], own[:, 1]
    o = np.argsort(ka)
    ka, fa = ka[o], fa[o]
    kb, fb = other[:, 0], other[:, 1]
    lo, hi = max(ka.min(), kb.min()), min(ka.max(), kb.max())
    m = (kb >= lo) & (kb <= hi)
    if m.sum() == 0:
        return 0.0
    return float(np.max(np.interp(kb[m], ka, fa) - fb[m]))


if __name__ == "__main__":
    t0 = time.time()
    print("=" * 74)
    print("H1  TRANSFER TEST OF THM. 2   (N=%d, %d populations per condition)"
          % (N, NPOP))
    print("=" * 74)
    print("""
  Fit Phi on population A, deploy on population B, measure B's win-rate loss
  against its own optimum at matched KL. Thm. 2 predicts 0.
""")
    conds = (("homogeneous (rho=1.0)", 1.0, 0.0),
             ("mild        (rho=0.7)", 0.7, 0.4),
             ("strong      (rho=0.2)", 0.2, 0.8))
    res = {}
    print("  %-24s %10s %10s %10s" % ("population type", "mean loss", "median",
                                      "worst"))
    for lab, rho, ss in conds:
        pops = [het_instance(n=14, U=3, rho=rho, scale_spread=ss, N=N, seed=s)
                for s in range(NPOP)]
        # each donor's Phi at every beta
        phis = {}
        for i, inst in enumerate(pops):
            d, warm = {}, []
            for beta in sorted(BETAS, reverse=True):
                p, _, _ = solve_unrestricted(inst, beta, NRES,
                                             seed_policies=warm)
                warm = [p]
                d[beta] = phi_from(inst, p, beta)
            phis[i] = d
        losses, pair_ids = [], []
        for j, target in enumerate(pops):
            donors = {i: phis[i] for i in range(NPOP) if i != j}
            own, trans = frontier_pair(target, donors)
            for i, tr in trans.items():
                losses.append(matched(own, tr))
                pair_ids.append((int(i), int(j)))       # (donor, target)
        losses = np.array(losses)

        # population-level bootstrap: resample POPULATIONS, not pairs. The 56
        # pairs share 8 populations (each appears as donor and target seven
        # times), so a pair-level s.e.m. treats correlated observations as
        # independent and is optimistic.
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(4000):
            keep = rng.choice(NPOP, NPOP, replace=True)
            cnt = np.bincount(keep, minlength=NPOP)
            wt = np.array([cnt[i] * cnt[j] for i, j in pair_ids], float)
            if wt.sum() > 0:
                boot.append(float((losses * wt).sum() / wt.sum()))
        boot = np.array(boot)

        res[lab] = dict(mean=float(losses.mean()),
                        median=float(np.median(losses)),
                        worst=float(losses.max()),
                        sem=float(losses.std(ddof=1) / np.sqrt(len(losses))),
                        sem_boot=float(boot.std(ddof=1)),
                        ci_lo=float(np.percentile(boot, 2.5)),
                        ci_hi=float(np.percentile(boot, 97.5)),
                        q25=float(np.percentile(losses, 25)),
                        q75=float(np.percentile(losses, 75)),
                        losses=[float(v) for v in losses],
                        pairs=pair_ids,
                        n=int(len(losses)))
        print("  %-24s %10.4f %10.4f %10.4f   boot s.e. %.4f  95%% CI [%.4f, %.4f]"
              % (lab, losses.mean(), np.median(losses), losses.max(),
                 boot.std(ddof=1), np.percentile(boot, 2.5),
                 np.percentile(boot, 97.5)))

    labs = [c[0] for c in conds]
    data = [np.array(res[l]["losses"]) for l in labs]
    ticks = ["homogeneous\n$\\rho{=}1.0,\\ \\kappa{=}0$",
             "mild\n$\\rho{=}0.7,\\ \\kappa{=}0.4$",
             "strong\n$\\rho{=}0.2,\\ \\kappa{=}0.8$"]

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    bp = ax.boxplot(data, widths=.55, showfliers=True, patch_artist=True,
                    medianprops=dict(color="k", lw=1.6),
                    flierprops=dict(marker="o", ms=3.5, mfc="none",
                                    mec="#444", alpha=.7))
    for patch, c in zip(bp["boxes"], ["#4C78A8", "#F58518", "#E45756"]):
        patch.set_facecolor(c)
        patch.set_alpha(.55)
    # means as white diamonds, so mean-vs-median is readable at a glance
    ax.plot(range(1, 4), [res[l]["mean"] for l in labs], "D",
            mfc="white", mec="k", ms=6, ls="none", label="mean", zorder=5)
    ax.axhline(0, color="k", lw=.8, ls=":")
    ax.set_xticklabels(ticks, fontsize=8.5)
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_ylabel("win-rate loss at matched KL")
    ax.set_title("Transfer loss of $\\Phi$ between populations", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "h1_transfer.png"), dpi=150)
    plt.close(fig)

    f = os.path.join(OUT, "summary.json")
    S = json.load(open(f)) if os.path.exists(f) else {}
    S["H1_transfer"] = res
    json.dump(S, open(f, "w"), indent=2, default=float)
    print("\ndone in %.1fs" % (time.time() - t0))
