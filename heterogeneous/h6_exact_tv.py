"""
H6: redo the H5 comparison using Shirali et al.'s EXACT methodology.

Ported from their public code (github.com/arashne/dahp,
"Pew Research experiments/utils/utils.py"). Three things H5 got only
approximately right:

  1. PAIRWISE MATRIX. They use Bradley-Terry probabilities,
         P[a,b] = sum_u p_u * sigma(r_a^u - r_b^u),
     not the hard win indicator 1{r_a > r_b} that core.win_matrix uses.
     NBC(q) = P @ q.

  2. MINIMAL TV. They solve a linear program for the exact minimum-TV
     distribution q that flips a given pair -- `solve_linear_program`:
         min  (1/2) sum_i s_i          [ = TV(q, uniform) ]
         s.t. s_i >= |q_i - 1/N|,
              (P[k1,:] - P[k2,:]) @ q <= -delta,
              sum q = 1,  q >= 0.
     H5 sampled random Dirichlet perturbations instead, which only gives an
     UPPER bound on the minimal TV. Their 0.23 is a true minimum; H5's 0.251
     is an upper bound, so the two were never directly comparable.

  3. WHICH FLIP. They minimise over ALL ordered pairs in the NBC ranking, not
     just the top-1 winner. Flipping some pair is easier than flipping the
     winner, so their statistic is systematically smaller.

  4. REWARD SCALE. Rewards come from Luce-Shepard on the per-type choice
     distribution, r_u = log p_u - mean(log p_u). Synthetic populations here
     are generated the same way rather than as unit normals, since the BT
     softness depends on the reward scale.

The question is unchanged: how does the TV induced by the inference budget N
compare with the TV actually needed to disturb the ranking?
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))

from core import selection_policy, group_ids       # noqa: E402

OUT = os.path.join(HERE, "results")
PEW_W = np.array([0.45, 0.48, 0.07])       # Republican / Democratic / Neither
NS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]


def luce_shepard_rewards(p):
    """Their estimate_rewards: centred log choice probabilities."""
    r = np.log(np.asarray(p, float) + 1e-15)
    return r - r.mean()


def bt_pairwise(R, p_u):
    """P[a,b] = sum_u p_u * sigma(r_a^u - r_b^u)   (their calculate_pairwise_matrix)."""
    n = R.shape[0]
    P = np.zeros((n, n))
    for u in range(R.shape[1]):
        e = np.exp(R[:, u])
        P += p_u[u] * (e[:, None] / (e[:, None] + e[None, :]))
    return P


def nbc(P, q):
    return P @ q


def min_tv_to_flip_pair(P, k1, k2, delta=1e-5, epsilon=1e-5):
    """Their solve_linear_program. Returns TV(q*, uniform) or None."""
    n = P.shape[0]
    c = np.concatenate([np.zeros(n), 0.5 * np.ones(n)])
    A, b = [], []
    for i in range(n):                       # s_i >= -epsilon
        row = np.zeros(2 * n); row[n + i] = -1
        A.append(row); b.append(epsilon)
    for i in range(n):                       # s_i >= 1/n - q_i
        row = np.zeros(2 * n); row[n + i] = -1; row[i] = -1
        A.append(row); b.append(-1.0 / n)
    for i in range(n):                       # s_i >= q_i - 1/n
        row = np.zeros(2 * n); row[n + i] = -1; row[i] = 1
        A.append(row); b.append(1.0 / n)
    row = np.zeros(2 * n)                    # k2 overtakes k1
    row[:n] = P[k1, :] - P[k2, :]
    A.append(row); b.append(-delta)
    A_eq = np.zeros((1, 2 * n)); A_eq[0, :n] = 1.0
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b),
                  A_eq=A_eq, b_eq=np.array([1.0]),
                  bounds=[(0, None)] * n + [(None, None)] * n, method="highs")
    return float(res.fun) if res.success else None


def min_tv_any_pair(P):
    """Their find_alternative: min over all ordered pairs of the NBC ranking."""
    base = nbc(P, np.ones(P.shape[0]) / P.shape[0])
    order = np.argsort(base)[::-1]
    best = np.inf
    for i, k1 in enumerate(order):
        for k2 in order[i + 1:]:
            v = min_tv_to_flip_pair(P, k1, k2)
            if v is not None:
                best = min(best, v)
    return best if np.isfinite(best) else None


def make_population(rng, n_opt, conc):
    """Per-type choice distributions -> Luce-Shepard rewards, as in their pipeline."""
    R = np.stack([luce_shepard_rewards(rng.dirichlet(np.ones(n_opt) * conc))
                  for _ in range(3)], axis=1)
    return R


def main():
    NPOP, NOPT, CONC = 400, 5, 1.2
    D0 = np.ones(NOPT) / NOPT

    min_tvs, induced, flips_any, flips_top = [], {N: [] for N in NS}, \
        {N: [] for N in NS}, {N: [] for N in NS}

    for s in range(NPOP):
        rng = np.random.default_rng(s)
        R = make_population(rng, NOPT, CONC)
        P = bt_pairwise(R, PEW_W)
        base = nbc(P, D0)
        base_rank = np.argsort(base)[::-1]

        v = min_tv_any_pair(P)
        if v is not None:
            min_tvs.append(v)

        rbar = R @ PEW_W
        gid, m = group_ids(rbar)
        for N in NS:
            DN = selection_policy(D0, gid, m, N, "bon")
            induced[N].append(0.5 * np.abs(DN - D0).sum())
            rank = np.argsort(nbc(P, DN))[::-1]
            flips_top[N].append(int(rank[0] != base_rank[0]))
            flips_any[N].append(int(not np.array_equal(rank, base_rank)))

    min_tvs = np.array(min_tvs)
    print("=" * 78)
    print("H6  EXACT METHODOLOGY (BT-soft NBC + their minimal-TV LP)")
    print("=" * 78)
    print("\n  %d synthetic Pew-like populations: %d options, 3 types at the Pew"
          % (NPOP, NOPT))
    print("  weights, Luce-Shepard rewards, uniform alternatives distribution.\n")
    print("  minimal TV that flips SOME pair of the NBC ranking (their statistic)")
    print("    median          : %.3f      [Shirali et al., 19 Pew surveys: 0.23]"
          % np.median(min_tvs))
    print("    25th percentile : %.3f" % np.percentile(min_tvs, 25))
    print("    solvable        : %d / %d" % (len(min_tvs), NPOP))

    print("\n  %5s %12s %16s %16s" % ("N", "induced TV", "ranking changed",
                                      "winner changed"))
    rows = {}
    for N in NS:
        tvm = float(np.median(induced[N]))
        fa, ft = float(np.mean(flips_any[N])), float(np.mean(flips_top[N]))
        rows[N] = dict(tv=tvm, flip_any=fa, flip_top=ft)
        print("  %5d %12.3f %15.1f%% %15.1f%%" % (N, tvm, 100 * fa, 100 * ft))

    med = float(np.median(min_tvs))
    first = next((N for N in NS if rows[N]["tv"] >= med), None)
    print("\n  smallest N whose induced TV exceeds the median flip threshold"
          " (%.3f): N = %s" % (med, first))

    f = os.path.join(OUT, "summary.json")
    S = json.load(open(f)) if os.path.exists(f) else {}
    S["H6"] = dict(min_tv_median=med,
                   min_tv_p25=float(np.percentile(min_tvs, 25)),
                   n_solvable=int(len(min_tvs)), n_pop=NPOP,
                   rows={str(k): v for k, v in rows.items()},
                   first_N_over_threshold=first)
    json.dump(S, open(f, "w"), indent=2, default=float)
    print("\n  written -> %s" % OUT)


if __name__ == "__main__":
    main()
