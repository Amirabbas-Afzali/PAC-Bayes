"""Correctness checks. Run:  .venv/Scripts/python.exe experiments/test_core.py"""

import numpy as np
from core import Instance, selection_policy, kl
from optimize import solve_pair

rng = np.random.default_rng(7)
FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        FAIL.append(name)


def rand_instance(n=8, judge_levels=None, tie_selector=False, N=4, kind="bon"):
    p_ref = rng.dirichlet(np.ones(n) * 1.5)
    if judge_levels is None:
        r = rng.normal(size=n)                      # injective judge
    else:
        r = rng.integers(0, judge_levels, n).astype(float)
    rhat = r.copy() if tie_selector else rng.normal(size=n)
    return Instance(p_ref, r, rhat, N, kind)


print("\n1. selection_policy is a distribution / N=1 is the identity")
for kind in ("bon", "won"):
    for lv in (None, 3):
        inst = rand_instance(judge_levels=lv, tie_selector=(lv is not None), kind=kind)
        p = rng.dirichlet(np.ones(inst.n))
        piT = selection_policy(p, inst.gid, inst.m_sel, 5, kind)
        pi1 = selection_policy(p, inst.gid, inst.m_sel, 1, kind)
        check(f"{kind} sums to 1 (ties={lv is not None})", abs(piT.sum() - 1) < 1e-12)
        check(f"{kind} N=1 identity", np.allclose(pi1, p, atol=1e-12))

print("\n2. tie-aware selection formula vs Monte Carlo")
for kind in ("bon", "won"):
    n, N, T = 6, 4, 400_000
    p = rng.dirichlet(np.ones(n))
    rhat = rng.integers(0, 3, n).astype(float)          # heavy ties
    gid = np.unique(rhat, return_inverse=True)[1]
    m = gid.max() + 1
    draws = rng.choice(n, size=(T, N), p=p)
    vals = rhat[draws]
    key = vals.max(1) if kind == "bon" else vals.min(1)
    is_ext = vals == key[:, None]
    u = rng.random((T, N)) * is_ext            # uniform tie-break among extremal
    pick = draws[np.arange(T), u.argmax(1)]
    emp = np.bincount(pick, minlength=n) / T
    ana = selection_policy(p, gid, m, N, kind)
    err = np.max(np.abs(emp - ana))
    check(f"{kind} MC agreement", err < 4e-3, f"max|emp-ana|={err:.2e}")

print("\n3. analytic gradient vs central finite differences")
for kind in ("bon", "won"):
    for lv, ts in ((None, False), (3, True), (2, False)):
        inst = rand_instance(n=9, judge_levels=lv, tie_selector=ts, N=5, kind=kind)
        beta = 0.13
        p = rng.dirichlet(np.ones(inst.n) * 2)
        g = inst.grad_p(p, beta)
        h, num = 1e-6, np.zeros(inst.n)
        for i in range(inst.n):
            e = np.zeros(inst.n); e[i] = h
            num[i] = (inst.objective(p + e, beta) - inst.objective(p - e, beta)) / (2 * h)
        # objective is evaluated off-simplex, so compare directly
        err = np.max(np.abs(g - num))
        check(f"{kind} grad (judge_levels={lv}, tied_sel={ts})", err < 2e-5,
              f"max err={err:.2e}")

print("\n4. THEORY CHECK A: injective judge => CTRL class is complete => gap = 0")
for kind in ("bon", "won"):
    for N in (2, 8):
        inst = rand_instance(n=9, judge_levels=None, tie_selector=False, N=N, kind=kind)
        for beta in (0.02, 0.2):
            _, Ju, _, Jc, _, _ = solve_pair(inst, beta, 24)
            check(f"{kind} N={N} beta={beta} gap~0", Ju - Jc < 1e-9,
                  f"gap={Ju - Jc:.2e}")

print("\n5. THEORY CHECK B: calibrated procedure (rhat == r, with judge ties) => gap = 0")
for kind in ("bon", "won"):
    for N in (2, 4, 8):
        inst = rand_instance(n=10, judge_levels=3, tie_selector=True, N=N, kind=kind)
        for beta in (0.02, 0.1, 0.5):
            _, Ju, _, Jc, _, _ = solve_pair(inst, beta, 32)
            check(f"{kind} N={N} beta={beta} gap~0", Ju - Jc < 1e-9,
                  f"gap={Ju - Jc:.2e}")

print("\n" + ("ALL PASS" if not FAIL else f"FAILURES: {FAIL}"))
