"""
Secondary finding: BoN and WoN are NOT on the same footing.

Write the win term in terms of the cumulative masses H_k (linear in p).
Abel summation gives, for an increasing level reward c,

    W_BoN = c_max      - sum_k (c_{k+1} - c_k) * H_k^N          [ CONCAVE ]
    W_WoN = c_min      + sum_k (c_{k+1} - c_k) * (1 - H_k)^N    [ CONVEX  ]

with (c_{k+1} - c_k) >= 0 in both cases. So

  * BoN:  W concave, -beta*KL strictly concave  =>  the InfAlign program is
          CONCAVE. Stationarity is sufficient; the Corollary-2 fixed point is
          the global optimum; multi-start is unnecessary.

  * WoN:  W convex, so the program is a difference of convex functions. It is
          non-concave whenever the win term dominates the entropy, i.e. at
          SMALL beta -- exactly the low-KL regime deployments use. The paper's
          Corollary 2 gives a stationary condition only; won_fp carries no
          global-optimality guarantee. WoN is their jailbreak-defence setting.

This script tests both claims numerically:
  (a) curvature: max eigenvalue of the win-term Hessian on the simplex tangent
  (b) can a single continuation path reach the global optimum?
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import Instance
from optimize import solve_unrestricted


def win_hessian(inst, p, h=1e-5):
    """Hessian of the WIN TERM only (beta=0 kills the KL part)."""
    n = inst.n
    H = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = h
        H[i] = (inst.grad_p(p + e, 0.0) - inst.grad_p(p - e, 0.0)) / (2 * h)
    return 0.5 * (H + H.T)


def tangent_max_eig(Hess):
    """Largest eigenvalue restricted to {v : sum v = 0}, the simplex tangent."""
    n = Hess.shape[0]
    Q = np.linalg.qr(np.column_stack([np.ones(n), np.eye(n)[:, :n - 1]]))[0][:, 1:]
    return float(np.linalg.eigvalsh(Q.T @ Hess @ Q).max())


def make(kind, n=10, N=4, seed=0):
    """Plain BoN/WoN on the judge reward itself (a calibrated procedure)."""
    rng = np.random.default_rng(seed)
    r = rng.normal(size=n)
    p_ref = rng.dirichlet(np.ones(n) * 2.0)
    return Instance(p_ref, r, r.copy(), N, kind)


print("=" * 74)
print("(a) CURVATURE OF THE WIN TERM  (max eigenvalue on simplex tangent)")
print("=" * 74)
print("\n  %5s %3s %6s %14s %14s" % ("kind", "N", "seed", "max eig", "verdict"))
summary = {"bon": [], "won": []}
for kind in ("bon", "won"):
    for N in (2, 4, 8):
        for seed in range(4):
            inst = make(kind, n=10, N=N, seed=seed)
            rng = np.random.default_rng(100 + seed)
            worst = -np.inf
            for _ in range(6):
                p = rng.dirichlet(np.ones(inst.n) * 1.5)
                worst = max(worst, tangent_max_eig(win_hessian(inst, p)))
            summary[kind].append(worst)
            verdict = "concave" if worst < 1e-6 else "NOT concave"
            print("  %5s %3d %6d %14.3e %14s" % (kind, N, seed, worst, verdict))
print("\n  BoN: max over all configs = %.3e   (expect <= 0)"
      % max(summary["bon"]))
print("  WoN: min over all configs = %.3e   (expect > 0)"
      % min(summary["won"]))

print("\n" + "=" * 74)
print("(b) DOES A SINGLE CONTINUATION PATH REACH THE GLOBAL OPTIMUM?")
print("=" * 74)
print("""
  The paper's Corollary 2 solves a fixed point; in practice one anneals beta
  and follows a single path. On a concave landscape that is enough. Here a pure
  continuation path (no restarts, warm-started down the beta ladder from p_ref)
  is compared against best-of-200 random restarts. A positive shortfall means
  the single path is trapped, i.e. stationarity is NOT sufficient and won_fp
  carries no global-optimality guarantee.

  (Counting 'distinct final values' across restarts would NOT show this: the
  softmax reparametrization makes even the concave BoN problem produce stalled
  runs at different values. Shortfall-vs-best is the meaningful statistic.)
""")

PBETAS = np.geomspace(0.005, 1.0, 12)


def continuation_path(inst, betas):
    """One warm-started sweep down the beta ladder, no random restarts."""
    out, warm = {}, []
    for beta in sorted(betas, reverse=True):
        p, J, _ = solve_unrestricted(inst, beta, n_restarts=0, seed_policies=warm)
        warm = [p]
        out[beta] = J
    return out


print("  %5s %3s %8s %13s %13s"
      % ("kind", "N", "beta", "mean short", "max short"))
for kind in ("bon", "won"):
    for N in (4, 8):
        agg = {b: [] for b in PBETAS}
        for seed in range(8):
            inst = make(kind, n=10, N=N, seed=seed)
            path = continuation_path(inst, PBETAS)
            for beta in PBETAS:
                _, Jbest, _ = solve_unrestricted(inst, beta, n_restarts=200,
                                                 seed=seed)
                agg[beta].append(max(0.0, Jbest - path[beta]))
        for beta in sorted(PBETAS)[:4]:
            v = np.array(agg[beta])
            print("  %5s %3d %8.4f %13.3e %13.3e" % (kind, N, beta, v.mean(), v.max()))
        print()
