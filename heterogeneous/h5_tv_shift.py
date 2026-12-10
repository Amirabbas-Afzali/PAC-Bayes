"""
H5: express the inference-time budget as a TV shift in the alternatives
distribution, and compare it against the paper's own perturbation experiment.

Shirali et al. Sec. 4.3 / Sec. 7 perturb the alternatives distribution D and
report how often NBC's ranking changes: across 19 Pew surveys, rankings change
in 20% of cases, and "in half the cases, a total variation distance of less
than 0.23 from uniform is enough to alter the rankings."

Under Best-of-N the operative alternatives distribution is pi_ref^BoN(N), not
pi_ref. So N induces a TV shift for free. Two questions:

  Q1  how large a TV shift does the deployment knob induce?
  Q2  per unit of TV, is a BoN-induced shift MORE disruptive than a generic
      one? BoN shifts are directional -- mass moves toward high-rbar responses
      -- so they need not behave like random perturbations of the same size.

Setup mirrors their real-data example: 5 options (like the Pew A-E response
scale), 3 types with the Pew weights (Republican .45, Democratic .48,
Neither .07), uniform D and pi_ref as they assume in Sec. 4.3.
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

OUT = os.path.join(HERE, "results")
NS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
PEW_W = np.array([0.45, 0.48, 0.07])
NOPT, NPOP = 5, 600


def tv(a, b):
    return 0.5 * float(np.abs(np.asarray(a) - np.asarray(b)).sum())


def nbc(M, w, D):
    """NBC(y) = sum_u w_u E_{z~D} 1{y > z | u}."""
    return np.einsum("u,uij,j->i", w, M, D)


def make_population(rng, rho, scale_spread):
    """5 options, 3 Pew-weighted types, uniform D and pi_ref."""
    g = rng.normal(size=NOPT)
    E = rng.normal(size=(NOPT, 3))
    Z = np.sqrt(rho) * g[:, None] + np.sqrt(max(0.0, 1 - rho)) * E
    R = Z * np.exp(scale_spread * rng.normal(size=3))[None, :]
    M = np.stack([win_matrix(R[:, u]) for u in range(3)])
    return R, M


def main():
    rng = np.random.default_rng(0)
    D0 = np.ones(NOPT) / NOPT

    print("=" * 78)
    print("H5  THE DEPLOYMENT KNOB AS A TV SHIFT  (5 options, Pew-weighted types)")
    print("=" * 78)

    for rho, ss in ((0.4, 0.5),):
        pops = []
        for s in range(NPOP):
            R, M = make_population(np.random.default_rng(s), rho, ss)
            rbar = R @ PEW_W
            gid, m = group_ids(rbar)
            pops.append((R, M, rbar, gid, m))

        # ---- Q1: TV induced by N, and the flip rate it produces ----------
        print("\n  Q1  TV shift induced by the inference budget\n")
        print("  %5s %12s %14s %16s"
              % ("N", "median TV", "mean TV", "winner flipped"))
        q1 = {}
        for N in NS:
            tvs, fl = [], []
            for R, M, rbar, gid, m in pops:
                DN = selection_policy(D0, gid, m, N, "bon")
                tvs.append(tv(DN, D0))
                fl.append(int(np.argmax(nbc(M, PEW_W, DN))
                              != np.argmax(nbc(M, PEW_W, D0))))
            q1[N] = dict(tv_med=float(np.median(tvs)), tv_mean=float(np.mean(tvs)),
                         flip=float(np.mean(fl)))
            print("  %5d %12.3f %14.3f %15.1f%%"
                  % (N, np.median(tvs), np.mean(tvs), 100 * np.mean(fl)))

        # ---- Q2: minimal TV needed to flip, under random shifts ----------
        print("\n  Q2  smallest RANDOM TV shift that flips the winner")
        print("      (their Pew finding: median < 0.23)\n")
        lam_grid = np.linspace(0.02, 1.0, 50)
        min_tv, never = [], 0
        for R, M, rbar, gid, m in pops:
            base = int(np.argmax(nbc(M, PEW_W, D0)))
            best = np.inf
            for lam in lam_grid:
                for _ in range(6):
                    Q = rng.dirichlet(np.ones(NOPT))
                    D = (1 - lam) * D0 + lam * Q
                    if int(np.argmax(nbc(M, PEW_W, D))) != base:
                        best = min(best, tv(D, D0))
                if np.isfinite(best) and lam > 0.5:
                    break
            if np.isfinite(best):
                min_tv.append(best)
            else:
                never += 1
        min_tv = np.array(min_tv)
        print("      flippable populations : %d / %d" % (len(min_tv), NPOP))
        print("      median minimal TV     : %.3f" % np.median(min_tv))
        print("      25th percentile       : %.3f" % np.percentile(min_tv, 25))

        # ---- Q2b: flip rate vs TV, BoN-induced vs random -----------------
        print("\n  Q2b  per unit of TV, is a BoN shift more disruptive?\n")
        bins = np.array([0.0, .1, .2, .3, .4, .5, .65, .8, 1.01])
        bon_pts, rnd_pts = [], []
        for R, M, rbar, gid, m in pops:
            base = int(np.argmax(nbc(M, PEW_W, D0)))
            for N in NS:
                DN = selection_policy(D0, gid, m, N, "bon")
                bon_pts.append((tv(DN, D0),
                                int(np.argmax(nbc(M, PEW_W, DN)) != base)))
            for lam in rng.uniform(0.05, 1.0, len(NS)):
                Q = rng.dirichlet(np.ones(NOPT))
                D = (1 - lam) * D0 + lam * Q
                rnd_pts.append((tv(D, D0),
                                int(np.argmax(nbc(M, PEW_W, D)) != base)))
        bon_pts, rnd_pts = np.array(bon_pts), np.array(rnd_pts)

        print("  %14s %12s %10s %12s %10s"
              % ("TV bin", "BoN flip", "n", "random flip", "n"))
        curve = {}
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            b = bon_pts[(bon_pts[:, 0] >= lo) & (bon_pts[:, 0] < hi)]
            r = rnd_pts[(rnd_pts[:, 0] >= lo) & (rnd_pts[:, 0] < hi)]
            if len(b) < 20 or len(r) < 20:
                continue
            curve[float(lo)] = dict(bon=float(b[:, 1].mean()),
                                    rnd=float(r[:, 1].mean()),
                                    n_bon=int(len(b)), n_rnd=int(len(r)))
            print("  [%.2f, %.2f) %11.1f%% %10d %11.1f%% %10d"
                  % (lo, hi, 100 * b[:, 1].mean(), len(b),
                     100 * r[:, 1].mean(), len(r)))

        # ---- figure ------------------------------------------------------
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
        axes[0].plot(NS, [q1[N]["tv_med"] for N in NS], "-o", color="#E45756",
                     label="TV induced by N")
        axes[0].axhline(np.median(min_tv), color="k", ls="--", lw=1,
                        label="median TV needed to flip (%.2f)" % np.median(min_tv))
        axes[0].axhline(0.23, color="gray", ls=":", lw=1,
                        label="paper's Pew figure (0.23)")
        axes[0].set_xscale("log", base=2)
        axes[0].set_xlabel("N  (inference-time budget)")
        axes[0].set_ylabel("TV$(\\pi_{ref}^{BoN(N)},\\ \\pi_{ref})$")
        axes[0].set_title("The deployment knob moves $D$ a long way", fontsize=10)
        axes[0].legend(fontsize=7)
        axes[0].grid(alpha=.3)

        ks = sorted(curve)
        ctr = [k + 0.05 for k in ks]
        axes[1].plot(ctr, [100 * curve[k]["bon"] for k in ks], "-o",
                     label="BoN-induced shift")
        axes[1].plot(ctr, [100 * curve[k]["rnd"] for k in ks], "-s",
                     label="random shift of same TV")
        axes[1].set_xlabel("TV distance from $\\pi_{ref}$")
        axes[1].set_ylabel("% of populations whose NBC winner changed")
        axes[1].set_title("Is a BoN shift unusually disruptive?", fontsize=10)
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=.3)
        fig.suptitle("Inference budget as a perturbation of the alternatives "
                     "distribution", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "h5_tv_raw_SUPERSEDED.png"), dpi=150)
        plt.close(fig)

        f = os.path.join(OUT, "summary.json")
        S = json.load(open(f)) if os.path.exists(f) else {}
        S["H5"] = dict(q1=q1, min_tv_median=float(np.median(min_tv)),
                       min_tv_p25=float(np.percentile(min_tv, 25)),
                       n_flippable=int(len(min_tv)), n_pop=NPOP, curve=curve)
        json.dump(S, open(f, "w"), indent=2, default=float)
        print("\n  written -> %s" % OUT)


if __name__ == "__main__":
    main()
