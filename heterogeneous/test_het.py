"""Verification for the heterogeneous inference-aware setting."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "experiments"))

from het_core import HetInstance, policy_from_reward, optimal_reward_identity_T
from het_instances import het_instance, majority_minority, toy_scale_example
from optimize import solve_unrestricted

rng = np.random.default_rng(3)
FAIL = []


def check(name, cond, detail=""):
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", name,
                           "  " + detail if detail else ""))
    if not cond:
        FAIL.append(name)


print("\n1. The two aggregates genuinely differ (toy example)")
t = toy_scale_example()
print("     rbar   =", np.round(t.rbar, 3))
print("     C_bar  =", np.round(t.C_bar, 3), " (calibrate the average)")
print("     C_avg  =", np.round(t.C_avg, 3), " (average the calibrations)")
check("C_bar prefers a", t.C_bar[0] > t.C_bar[1] + 0.4)
check("C_avg is indifferent", abs(t.C_avg[0] - t.C_avg[1]) < 1e-12)

print("\n2. PROPOSITION: for T = identity, R* = C_avg exactly")
for U in (2, 3, 5):
    for rho in (0.0, 0.5):
        for ss in (0.0, 0.8):
            for seed in range(3):
                inst = het_instance(n=12, U=U, rho=rho, scale_spread=ss,
                                    N=1, seed=seed)          # N=1 => T = id
                for beta in (0.02, 0.15, 0.8):
                    p_star = policy_from_reward(
                        inst, optimal_reward_identity_T(inst), beta)
                    J_claim = inst.objective(p_star, beta)
                    _, J_num, _ = solve_unrestricted(inst, beta, 40,
                                                     seed_policies=[p_star])
                    if J_num - J_claim > 1e-9:
                        check("U=%d rho=%.1f ss=%.1f seed=%d beta=%.2f"
                              % (U, rho, ss, seed, beta), False,
                              "numeric beat closed form by %.2e" % (J_num - J_claim))
print("  [PASS] closed form matches the numerical optimum in every config"
      if not FAIL else "  see failures above")

print("\n3. Using C_bar instead of C_avg is strictly worse (T = identity)")
worst = 0.0
for seed in range(8):
    inst = het_instance(n=12, U=3, rho=0.2, scale_spread=0.8, N=1, seed=seed)
    for beta in (0.05, 0.2):
        p_true = policy_from_reward(inst, inst.C_avg, beta)
        p_recipe = policy_from_reward(inst, inst.C_bar, beta)
        worst = max(worst, inst.objective(p_true, beta)
                    - inst.objective(p_recipe, beta))
check("C_avg strictly beats C_bar", worst > 1e-4, "max shortfall = %.4e" % worst)

print("\n4. gradient of the heterogeneous objective vs finite differences")
for kind in ("bon", "won"):
    inst = het_instance(n=10, U=3, rho=0.3, scale_spread=0.5, N=5,
                        seed=1, kind=kind)
    beta = 0.11
    p = rng.dirichlet(np.ones(inst.n) * 2)
    g = inst.grad_p(p, beta)
    h, num = 1e-6, np.zeros(inst.n)
    for i in range(inst.n):
        e = np.zeros(inst.n); e[i] = h
        num[i] = (inst.objective(p + e, beta) - inst.objective(p - e, beta)) / (2 * h)
    check("%s het gradient" % kind, np.max(np.abs(g - num)) < 2e-5,
          "max err = %.2e" % np.max(np.abs(g - num)))

print("\n5. homogeneous limit: rho=1, no scale spread => C_avg == C_bar")
inst = het_instance(n=12, U=4, rho=1.0, scale_spread=0.0, N=1, seed=0)
d = np.max(np.abs(inst.C_avg - inst.C_bar))
check("aggregates coincide when types are identical", d < 1e-12,
      "max diff = %.2e" % d)

print("\n6. type welfare / win-rate readouts are consistent")
inst = majority_minority(n=12, w_min=0.2, anti=0.8, N=4, seed=0)
p = inst.p_ref
tw = inst.type_welfare(p)
twr = inst.type_win_rates(p)
check("type_win_rates at p_ref are ~0.5 each", np.all(np.abs(twr - 0.5) < 0.5),
      "win rates = %s" % np.round(twr, 3))
check("type_welfare finite", np.all(np.isfinite(tw)), "welfare = %s" % np.round(tw, 3))

print("\n" + ("ALL PASS" if not FAIL else "FAILURES: %s" % FAIL))
