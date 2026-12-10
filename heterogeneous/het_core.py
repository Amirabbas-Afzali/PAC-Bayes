"""
Inference-aware alignment for a HETEROGENEOUS population.

Objective (InfAlign Def. 5 with a population in place of a single judge):

    J(pi) = sum_u w_u * W_{r_u}^T(pi > pi_ref)  -  beta * KL(pi || pi_ref)

Because the win term is still linear in pi^T, everything reduces to a single
coefficient vector

    c(y) = sum_u w_u * C_{r_u, pi_ref^T}(y)

so the machinery in ../experiments/core.py carries over verbatim once `c` is
replaced. HetInstance therefore subclasses core.Instance and overrides `c`.

TWO SCALARS THAT ARE NOT THE SAME
---------------------------------
    C_avg(y) = sum_u w_u C_{r_u, pi_ref}(y)     "average the calibrations"
    C_bar(y) = C_{rbar, pi_ref}(y)              "calibrate the average"

For T = identity the optimum is exactly R* = C_avg (two-line proposition:
the objective is linear in pi with coefficient c, so pi* ∝ pi_ref e^{c/beta}).
C_bar is what you get by training one reward model on pooled preference data
and following the InfAlign-CTRL recipe. They differ whenever types disagree,
and C_avg is invariant to per-type reward rescaling while C_bar is not.

WHY WE DO NOT MEASURE "BEST Phi o C_bar"
----------------------------------------
With continuous rewards rbar is injective, its level sets are singletons, and
{Phi o C_bar} is therefore the set of ALL rewards -- a complete class, gap
trivially zero. That is the same vacuity trap that made the naive version of
the homogeneous experiment meaningless.

The meaningful object is the Phi the RECIPE prescribes. InfAlign Thm. 2 (the
model-agnostic property) states that for calibrated T the win-rate/KL tradeoff
is independent of r and pi_ref, which is exactly what licenses tuning Phi on a
toy model and transferring it. Under heterogeneity the objective depends on the
type PROFILE, not on any single reward's calibration, so that transfer should
fail. `surrogate()` builds the homogeneous instance a practitioner believes
they are solving; the recipe is fitted there and evaluated here.
"""

import os
import sys

import numpy as np

_EXP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "experiments")
if _EXP not in sys.path:
    sys.path.insert(0, _EXP)

from core import Instance, win_matrix, selection_policy, kl   # noqa: E402


class HetInstance(Instance):
    """
    p_ref : (n,)      reference policy
    R     : (n, U)    per-type rewards, column u is r(.; u)
    w     : (U,)      population weights over user types
    rhat  : (n,)      SELECTOR reward the inference-time procedure ranks by
    """

    def __init__(self, p_ref, R, w, rhat, N, kind="bon"):
        R = np.asarray(R, float)
        w = np.asarray(w, float)
        w = w / w.sum()
        rbar = R @ w
        super().__init__(p_ref, rbar, rhat, N, kind)

        self.R, self.w, self.U = R, w, R.shape[1]
        self.rbar = rbar

        # per-type win matrices
        self.M_u = np.stack([win_matrix(R[:, u]) for u in range(self.U)])

        # heterogeneous objective coefficient  c = sum_u w_u C_{r_u, pi_ref^T}
        self.c = np.einsum("u,uij,j->i", self.w, self.M_u, self.pi_ref_T)

        # the two scalars, calibrated under the BASE policy
        self.C_types = np.einsum("uij,j->ui", self.M_u, self.p_ref)   # (U, n)
        self.C_avg = self.w @ self.C_types                            # (n,)
        self.C_bar = self.C_ref                                       # from super()

    # -- diagnostics -------------------------------------------------------

    def type_welfare(self, p):
        """E[r_u] under the inference-time policy, per type."""
        piT = selection_policy(p, self.gid, self.m_sel, self.N, self.kind)
        return self.R.T @ piT

    def type_win_rates(self, p):
        """W_{r_u}^T(p > p_ref) per type."""
        piT = selection_policy(p, self.gid, self.m_sel, self.N, self.kind)
        return np.einsum("uij,j->ui", self.M_u, self.pi_ref_T) @ piT

    def surrogate(self):
        """
        The homogeneous instance a practitioner believes they are solving: one
        reward model trained on pooled preferences, i.e. rbar. Fitting the
        recipe here and evaluating on `self` is the misspecification.
        """
        return Instance(self.p_ref, self.rbar, self.rhat, self.N, self.kind)

    def disagreement(self):
        """Mean pairwise 1 - Kendall-style agreement between type orderings,
        weighted by p_ref. 0 = all types rank identically."""
        tot, wsum = 0.0, 0.0
        for a in range(self.U):
            for b in range(a + 1, self.U):
                A = self.M_u[a] - 0.5
                B = self.M_u[b] - 0.5
                agree = np.sign(A) * np.sign(B)
                v = self.p_ref @ agree @ self.p_ref
                ww = self.w[a] * self.w[b]
                tot += ww * (1.0 - v) / 2.0
                wsum += ww
        return float(tot / wsum) if wsum > 0 else 0.0


def optimal_reward_identity_T(inst):
    """R* for T = identity. Exactly C_avg (the two-line proposition)."""
    return inst.C_avg.copy()


def policy_from_reward(inst, R, beta):
    """pi ∝ pi_ref exp(R/beta)."""
    th = np.log(inst.p_ref) + np.asarray(R, float) / beta
    th -= th.max()
    e = np.exp(th)
    return e / e.sum()


# --------------------------------------------------------------------------
# scalar aggregation rules usable as a BoN SELECTOR
# --------------------------------------------------------------------------

def aggregate_selector(R, w, p_ref, rule="mean"):
    """
    Build a scalar selector reward from per-type rewards.

      mean        utilitarian, sum_u w_u r_u        (scale-sensitive)
      calibrated  sum_u w_u C_{r_u,p_ref}           (scale-free / Borda-like)
      maxmin      min_u C_{r_u,p_ref}               (egalitarian, scale-free)
      nash        sum_u w_u log C_{r_u,p_ref}       (Nash welfare, scale-free)
    """
    R = np.asarray(R, float)
    w = np.asarray(w, float) / np.sum(w)
    if rule == "mean":
        return R @ w
    C = np.stack([win_matrix(R[:, u]) @ p_ref for u in range(R.shape[1])])
    if rule == "calibrated":
        return w @ C
    if rule == "maxmin":
        return C.min(axis=0)
    if rule == "nash":
        return w @ np.log(np.maximum(C, 1e-12))
    raise ValueError(rule)
