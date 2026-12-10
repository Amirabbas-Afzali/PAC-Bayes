"""
Section 10 implementation checks. These test mathematical behaviour, not just
that the code runs. Run this before any experiment stage.

    python bon_alpha_experiment/checks.py
"""

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bon_core import (ALPHA_MAX, alpha_score, baseline_scores,             # noqa: E402
                      bon_distribution, calibrate, gen_A, gen_B,
                      group_scores, initial_grid, phi, type_welfare)

FAIL = []


def check(name, ok, detail=""):
    print("  [%s] %-58s %s" % ("PASS" if ok else "FAIL", name, detail))
    if not ok:
        FAIL.append(name)


def q_of(scores, p, N):
    order, gstart, _ = group_scores(scores)
    return bon_distribution(p, order, gstart, N)


# --------------------------------------------------------------------------

def fixture():
    R = np.array([[8., 3., 9.], [5., 5., 7.], [7., 9., 9.]])
    w = np.array([0.5, 0.3, 0.2])
    p = np.full(3, 1.0 / 3.0)
    return R, w, p


def test_fixture():
    R, w, p = fixture()
    C = calibrate(R, p)
    want = np.array([[5 / 6, 1 / 6, 2 / 3],
                     [1 / 6, 1 / 2, 1 / 6],
                     [1 / 2, 5 / 6, 2 / 3]])
    check("10.1 fixture C matrix", np.allclose(C, want, atol=1e-12),
          "max err %.2e" % np.abs(C - want).max())
    pop = C @ w
    check("10.1 fixture pop scores (0.6, 4/15, 19/30)",
          np.allclose(pop, [0.6, 4 / 15, 19 / 30], atol=1e-12))
    check("10.1 fixture pool scores (6.7, 5.4, 8.0)",
          np.allclose(R @ w, [6.7, 5.4, 8.0], atol=1e-12))


def test_basic():
    rng = np.random.default_rng(0)
    R, w, p = gen_B(rng, n=9, K=3)
    C = calibrate(R, p)
    check("10.1 C shape and range", C.shape == (9, 3)
          and C.min() > 0 and C.max() <= 1.0)
    check("10.2 p @ C == 0.5 for every type",
          np.allclose(p @ C, 0.5, atol=1e-12),
          "max dev %.2e" % np.abs(p @ C - 0.5).max())
    logC = np.log(C)
    ok = True
    for N in (1, 2, 5, 17):
        for a in (0.0, 0.5, 1.0, 3.0, 32.0):
            q = q_of(alpha_score(logC, w, a), p, N)
            ok &= q.min() >= -1e-15 and abs(q.sum() - 1) < 1e-12
    check("10.3 q nonnegative and sums to 1", ok)

    ok = True
    for a in (0.0, 1.0, 7.0):
        ok &= np.allclose(q_of(alpha_score(logC, w, a), p, 1), p, atol=1e-15)
    ok &= np.allclose(q_of(np.zeros(9), p, 1), p, atol=1e-15)
    check("10.4 N=1 gives q=p for every selector", ok)

    base = baseline_scores(C, logC, w, R)
    ok = True
    for N in (2, 8, 64):
        ok &= np.allclose(q_of(alpha_score(logC, w, 0.0), p, N),
                          q_of(base["pop_alpha0"], p, N), atol=1e-10)
        ok &= np.allclose(q_of(alpha_score(logC, w, 1.0), p, N),
                          q_of(base["response_nash_alpha1"], p, N), atol=1e-10)
    check("10.5 alpha=0 -> pop, alpha=1 -> response-Nash", ok)

    ok = all(np.allclose(q_of(np.zeros(9), p, N), p, atol=1e-14)
             for N in (1, 2, 9, 64))
    check("10.6 constant selector gives q=p for every N", ok)

    s = np.arange(9.0)
    ytop = 8
    ok = all(abs(q_of(s, p, N)[ytop] - (1 - (1 - p[ytop]) ** N)) < 1e-12
             for N in (1, 2, 5, 40))
    check("10.7 unique top gets 1-(1-p)^N", ok)


def test_enumeration():
    """10.8 brute force over all sample-index sequences, n=3, N=2,3,4."""
    p = np.array([0.2, 0.5, 0.3])
    cases = {"distinct": np.array([0.1, 0.7, 0.4]),
             "tied top": np.array([0.7, 0.7, 0.2]),
             "all tied": np.array([0.5, 0.5, 0.5])}
    ok, worst = True, 0.0
    for tag, s in cases.items():
        for N in (2, 3, 4):
            brute = np.zeros(3)
            for seq in itertools.product(range(3), repeat=N):
                pr = np.prod([p[i] for i in seq])
                best = max(s[i] for i in seq)
                win = [i for i in seq if s[i] == best]     # POSITIONS
                for i in win:
                    brute[i] += pr / len(win)
            got = q_of(s, p, N)
            d = np.abs(brute - got).max()
            worst = max(worst, d)
            ok &= d < 1e-12
    check("10.8 group formula == exhaustive enumeration", ok,
          "max err %.2e" % worst)


def test_invariances():
    rng = np.random.default_rng(3)
    R, w, p = gen_B(rng, n=11, K=3)
    C = calibrate(R, p)
    logC = np.log(C)

    # 10.9 identical strict rankings -> every selector agrees
    base_col = rng.normal(size=11)
    R2 = np.column_stack([base_col, 2.0 * base_col + 1.0, 0.5 * base_col])
    w2 = np.array([0.5, 0.3, 0.2])
    C2 = calibrate(R2, p)
    lg2 = np.log(C2)
    b2 = baseline_scores(C2, lg2, w2, R2)
    ref = q_of(b2["pop_alpha0"], p, 8)
    ok = True
    for a in (0.0, 1.0, 4.0, 32.0):
        ok &= np.allclose(q_of(alpha_score(lg2, w2, a), p, 8), ref, atol=1e-12)
    for k in ("pool", "response_nash_alpha1", "max_min"):
        ok &= np.allclose(q_of(b2[k], p, 8), ref, atol=1e-12)
    check("10.9 identical rankings -> one common q", ok)

    # 10.10 pop maximises population-average win rate among candidate selectors
    bl = baseline_scores(C, logC, w, R)
    ok = True
    for N in (2, 8, 32):
        vpop = type_welfare(q_of(bl["pop_alpha0"], p, N), C) @ w
        for k, s in bl.items():
            if k == "pool":
                continue
            ok &= type_welfare(q_of(s, p, N), C) @ w <= vpop + 1e-10
        for a in (0.5, 1.0, 3.0, 16.0):
            ok &= (type_welfare(q_of(alpha_score(logC, w, a), p, N), C) @ w
                   <= vpop + 1e-10)
    check("10.10 pop maximises mean win rate among candidates", ok)

    # 10.11 pool maximises expected pooled reward
    rb = R @ w
    ok = True
    for N in (2, 8, 32):
        vp = q_of(bl["pool"], p, N) @ rb
        for k, s in bl.items():
            if k == "pool":
                continue
            ok &= q_of(s, p, N) @ rb <= vp + 1e-10
        for a in (0.0, 1.0, 8.0):
            ok &= q_of(alpha_score(logC, w, a), p, N) @ rb <= vp + 1e-10
    check("10.11 pool maximises expected pooled reward", ok)

    # 10.13 positive rescale / shift preserve C and the alpha family
    R3 = R * np.array([3.0, 0.5, 7.0])[None, :] + np.array([1.0, -2.0, 0.0])
    C3 = calibrate(R3, p)
    ok = np.allclose(C3, C, atol=1e-14)
    for a in (0.0, 1.0, 5.0):
        ok &= np.allclose(q_of(alpha_score(np.log(C3), w, a), p, 8),
                          q_of(alpha_score(logC, w, a), p, 8), atol=1e-14)
    check("10.13 rescale/shift invariance of C and alpha family", ok)

    # 10.14 permutation equivariance
    pr = np.random.default_rng(7).permutation(11)
    Cp, pp = calibrate(R[pr], p[pr]), p[pr]
    qa = q_of(alpha_score(np.log(Cp), w, 2.0), pp, 8)
    qb = q_of(alpha_score(logC, w, 2.0), p, 8)[pr]
    ok = np.allclose(qa, qb, atol=1e-14)
    pc = np.array([2, 0, 1])
    Cc = calibrate(R[:, pc], p)
    ok &= np.allclose(alpha_score(np.log(Cc), w[pc], 2.0),
                      alpha_score(logC, w, 2.0), atol=1e-14)
    check("10.14 response and type permutation equivariance", ok)


def test_score_equivalence():
    """2.1 stable log-power-mean has the same ordering as the direct phi form."""
    rng = np.random.default_rng(11)
    ok, worst = True, 0.0
    for _ in range(40):
        R, w, p = gen_B(rng, n=12, K=3)
        C = calibrate(R, p)
        logC = np.log(C)
        for a in (0.0, 0.3, 0.9999, 1.0, 1.0001, 2.0, 6.0):
            direct = (phi(C, a) @ w) if a != 1.0 else (np.log(C) @ w)
            stable = alpha_score(logC, w, a)
            d = np.abs(np.argsort(np.argsort(direct))
                       - np.argsort(np.argsort(stable))).max()
            worst = max(worst, d)
            ok &= d == 0
    check("2.1 stable score matches direct phi ordering", ok,
          "max rank deviation %d" % worst)


def test_tie_sensitivity():
    """4.1 re-evaluate with tie_tol 1e-14 and 1e-10; count material changes."""
    rng = np.random.default_rng(13)
    flagged, worst = 0, 0.0
    for _ in range(60):
        R, w, p = gen_A(rng)
        C = calibrate(R, p)
        logC = np.log(C)
        for a in (0.0, 1.0, 4.0, 32.0):
            s = alpha_score(logC, w, a)
            for N in (4, 16, 64):
                qs = []
                for tol in (1e-14, 1e-12, 1e-10):
                    o, g, _ = group_scores(s, tie_tol=tol)
                    qs.append(bon_distribution(p, o, g, N))
                d = max(np.abs(qs[0] - qs[1]).max(), np.abs(qs[1] - qs[2]).max())
                worst = max(worst, d)
                flagged += int(d > 1e-8)
    check("4.1 tie-tolerance sensitivity", flagged == 0,
          "flagged %d, max |dq| %.2e" % (flagged, worst))


if __name__ == "__main__":
    print("=" * 84)
    print("SECTION 10 IMPLEMENTATION CHECKS")
    print("=" * 84 + "\n")
    test_fixture()
    test_basic()
    test_enumeration()
    test_invariances()
    test_score_equivalence()
    test_tie_sensitivity()
    print("\n" + ("ALL CHECKS PASSED" if not FAIL
                  else "FAILED: %s" % ", ".join(FAIL)))
    sys.exit(1 if FAIL else 0)
