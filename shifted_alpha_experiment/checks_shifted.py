"""
Section 11 correctness checks for the shifted-alpha experiment.

    python shifted_alpha_experiment/checks_shifted.py
"""

import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bon_alpha_experiment"))

from bon_core import alpha_score, bon_distribution, group_scores        # noqa: E402
from shifted_core import (BUDGETS, OFFSETS, ShiftedInstance,            # noqa: E402
                          alpha_grid, frontier_F, gen_A, gen_B,
                          nondominated, shifted_score)

FAIL = []


def check(name, ok, detail=""):
    print("  [%s] %-60s %s" % ("PASS" if ok else "FAIL", name, detail))
    if not ok:
        FAIL.append(name)


def q_of(s, p, N):
    o, g, _ = group_scores(s)
    return bon_distribution(p, o, g, N)


def main():
    print("=" * 88)
    print("SECTION 11 CORRECTNESS CHECKS  (shifted-alpha family)")
    print("=" * 88 + "\n")
    rng = np.random.default_rng(20260930)

    # offset zero reproduces the original implementation
    worst = 0.0
    for _ in range(30):
        R, w, p = gen_B(rng)
        inst = ShiftedInstance(R, w, p)
        logC = np.log(inst.C)
        for a in (0.0, 0.5, 0.9999, 1.0, 1.0001, 2.0, 8.0, 64.0):
            s_new = shifted_score(inst.logCd(0.0), inst.w, a)
            s_old = alpha_score(logC, inst.w, a)
            r1 = np.argsort(np.argsort(s_new))
            r2 = np.argsort(np.argsort(s_old))
            worst = max(worst, float(np.abs(r1 - r2).max()))
    check("11.1 offset zero reproduces the original ordering", worst == 0,
          "max rank deviation %d" % worst)

    # alpha zero gives the population-average selector for every offset
    ok, wd = True, 0.0
    for _ in range(30):
        R, w, p = gen_A(rng)
        inst = ShiftedInstance(R, w, p)
        ref = inst.evaluate(0.0, 0.0)
        for d in OFFSETS:
            got = inst.evaluate(0.0, d)
            for N in BUDGETS:
                wd = max(wd, abs(got[N][0] - ref[N][0]),
                         abs(got[N][1] - ref[N][1]))
                ok &= wd < 1e-12
    check("11.2 alpha=0 is offset-invariant (population-average selector)", ok,
          "max |dM|,|dL| %.2e" % wd)

    # budget one gives the reference and welfare 1/2 for every type
    ok, wd = True, 0.0
    for _ in range(20):
        R, w, p = gen_B(rng)
        inst = ShiftedInstance(R, w, p)
        for a, d in ((0.0, 0.0), (1.0, 0.03), (7.0, 3.0), (64.0, 1.0)):
            r = inst.evaluate(a, d)[1]
            wd = max(wd, abs(r[0] - 0.5), abs(r[1] - 0.5),
                     float(np.abs(r[2] - 0.5).max()))
            ok &= wd < 1e-12
    check("11.3 N=1 gives reference welfare 1/2 for every type", ok,
          "max dev %.2e" % wd)

    # nonnegative, sums to one
    ok, wd = True, 0.0
    for _ in range(20):
        R, w, p = gen_B(rng)
        inst = ShiftedInstance(R, w, p)
        for a in (0.0, 1.0, 3.0, 64.0):
            for d in OFFSETS:
                s = shifted_score(inst.logCd(d), inst.w, a)
                for N in BUDGETS:
                    q = q_of(s, p, N)
                    wd = max(wd, abs(q.sum() - 1.0))
                    ok &= q.min() >= -1e-15 and wd < 1e-12
    check("11.4 every q is nonnegative and sums to one", ok,
          "max |sum-1| %.2e" % wd)

    # constant selector returns the reference for every budget
    R, w, p = gen_A(rng)
    ok = all(np.allclose(q_of(np.zeros(p.size), p, N), p, atol=1e-14)
             for N in BUDGETS)
    check("11.5 constant selector returns the reference at every budget", ok)

    # expanded frontier never below baseline at jointly feasible thresholds
    alphas = alpha_grid()
    ok, worst_neg, njoint = True, 0.0, 0
    for _ in range(8):
        R, w, p = gen_A(rng)
        inst = ShiftedInstance(R, w, p)
        Mz, Lz, Me, Le = [], [], [], []
        for a in alphas[::7]:
            for d in OFFSETS:
                r = inst.evaluate(a, d)[16]
                Me.append(r[0])
                Le.append(r[1])
                if d == 0.0:
                    Mz.append(r[0])
                    Lz.append(r[1])
        Fz, Fe = frontier_F(Mz, Lz), frontier_F(Me, Le)
        m = np.isfinite(Fz) & np.isfinite(Fe)
        njoint += int(m.sum())
        diff = Fe[m] - Fz[m]
        if diff.size:
            worst_neg = min(worst_neg, float(diff.min()))
            ok &= diff.min() > -1e-12
    check("11.6 expanded frontier never below baseline", ok,
          "min gap %.2e over %d thresholds" % (worst_neg, njoint))

    # tie-breaking simulation against the exact group formula
    p3 = np.array([0.2, 0.5, 0.3])
    ok, worst = True, 0.0
    for s in (np.array([0.1, 0.7, 0.4]), np.array([0.7, 0.7, 0.2])):
        for N in (2, 3, 4):
            brute = np.zeros(3)
            for seq in itertools.product(range(3), repeat=N):
                pr = np.prod([p3[i] for i in seq])
                best = max(s[i] for i in seq)
                wins = [i for i in seq if s[i] == best]
                for i in wins:
                    brute[i] += pr / len(wins)
            d = float(np.abs(brute - q_of(s, p3, N)).max())
            worst = max(worst, d)
            ok &= d < 1e-12
    check("11.7 tie-breaking matches exact enumeration", ok,
          "max err %.2e" % worst)

    # tie tolerance audit
    flagged, wd = 0, 0.0
    for _ in range(25):
        R, w, p = gen_B(rng)
        inst = ShiftedInstance(R, w, p)
        for a in (0.0, 1.0, 8.0, 64.0):
            for d in (0.0, 0.03, 3.0):
                s = shifted_score(inst.logCd(d), inst.w, a)
                for N in (4, 16, 64):
                    qs = []
                    for tol in (1e-14, 1e-12, 1e-10):
                        o, g, _ = group_scores(s, tie_tol=tol)
                        qs.append(bon_distribution(p, o, g, N))
                    dd = max(np.abs(qs[0] - qs[1]).max(),
                             np.abs(qs[1] - qs[2]).max())
                    wd = max(wd, dd)
                    flagged += int(dd > 1e-8)
    check("11.8 tie-tolerance audit (1e-14 / 1e-12 / 1e-10)", flagged == 0,
          "flagged %d, max |dq| %.2e" % (flagged, wd))

    # nondominated filter sanity
    M = np.array([0.5, 0.6, 0.6, 0.4, 0.55])
    L = np.array([0.5, 0.4, 0.3, 0.6, 0.45])
    # only index 2 = (0.60, 0.30) is dominated, by index 1 = (0.60, 0.40):
    # equal M, strictly greater L. The rest are mutually nondominated.
    nd = set(nondominated(M, L).tolist())
    check("frontier filter drops dominated points", nd == {0, 1, 3, 4},
          "kept %s" % sorted(nd))

    print("\n" + ("ALL CHECKS PASSED" if not FAIL
                  else "FAILED: %s" % ", ".join(FAIL)))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
