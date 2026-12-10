"""
Shifted-alpha selector family and frontier machinery.

Reuses the exact tie-aware Best-of-N evaluator, deterministic half-tie
calibration and generators from ../bon_alpha_experiment/bon_core.py, which
already passed its own eighteen mathematical checks. Only the selector changes.

    phi_{alpha,delta}(t) = ((t+delta)^(1-alpha) - 1)/(1-alpha),   alpha != 1
                         = log(t+delta),                          alpha == 1

The original family is the slice delta = 0. At alpha = 0 every offset gives the
same population-average calibrated selector, so the offset is inert there.

Frontier coordinates per instance and budget:
    M = sum_u w_u v_u      population-average win rate
    L = min_{u: w_u>0} v_u worst-type win rate
both against the UNPROCESSED reference policy.
"""

import os
import sys

import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bon_alpha_experiment"))

from bon_core import (bon_distribution, calibrate, gen_A, gen_B,        # noqa: E402,F401
                      group_scores, initial_grid)

BUDGETS = [1, 2, 4, 8, 16, 32, 64]
OFFSETS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
TAUS = np.round(np.arange(0.0, 1.0 + 1e-9, 0.01), 2)
NEAR_ONE = 1e-4


# --------------------------------------------------------------------------
# selector
# --------------------------------------------------------------------------

def alpha_grid():
    """Spec section 4, unioned with the previous experiment's alpha grid."""
    g = np.concatenate([np.arange(0.0, 2.0 + 1e-9, 0.05),
                        np.arange(2.25, 8.0 + 1e-9, 0.25),
                        np.arange(9.0, 16.0 + 1e-9, 1.0),
                        np.array([20.0, 24.0, 32.0, 48.0, 64.0]),
                        initial_grid()])
    return dedup(g)


def dedup(g, tol=1e-9):
    g = np.sort(np.asarray(g, float))
    keep = [g[0]]
    for x in g[1:]:
        if x - keep[-1] > tol:
            keep.append(x)
    out = np.array(keep)
    for exact in (0.0, 1.0):
        j = np.argmin(np.abs(out - exact))
        if abs(out[j] - exact) < tol:
            out[j] = exact
        else:
            out = np.sort(np.append(out, exact))
    return out


def shifted_score(logCd, w, alpha):
    """
    Log weighted power mean of (c + delta), given logCd = log(C + delta).
    Order-equivalent to sum_u w_u phi_{alpha,delta}(c_u) for fixed alpha.

    Near alpha = 1 the spec's centred form is used to avoid cancellation:
        ell = m + log1p(sum_u w_u expm1(p (x_u - m))) / p,  p = 1 - alpha
    with the exact limit m at p = 0.
    """
    p = 1.0 - alpha
    m = logCd @ w
    if alpha == 1.0:
        return m
    if abs(p) < NEAR_ONE:
        inner = np.sum(w[None, :] * np.expm1(p * (logCd - m[:, None])), axis=1)
        return m + np.log1p(inner) / p
    return logsumexp(np.log(w)[None, :] + p * logCd, axis=1) / p


# --------------------------------------------------------------------------
# per-instance evaluation
# --------------------------------------------------------------------------

class ShiftedInstance:
    """Caches calibration, log(C+delta), and results keyed by tie-group signature."""

    def __init__(self, R, w, p):
        self.R, self.p = np.asarray(R, float), np.asarray(p, float)
        w = np.asarray(w, float)
        self.keep = w > 0                      # exclude zero-weight types
        self.w = w[self.keep] / w[self.keep].sum()
        self.C = calibrate(self.R, self.p)[:, self.keep]
        self._logCd = {}
        self._cache = {}
        self.n_rankings = 0

    def logCd(self, delta):
        d = round(float(delta), 12)
        v = self._logCd.get(d)
        if v is None:
            v = np.log(self.C + d)
            self._logCd[d] = v
        return v

    def evaluate(self, alpha, delta):
        """{N: (M, L, v)} for every budget."""
        s = shifted_score(self.logCd(delta), self.w, alpha)
        order, gstart, _ = group_scores(s)
        key = (order.tobytes(), gstart.tobytes())
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        self.n_rankings += 1
        out = {}
        for N in BUDGETS:
            q = bon_distribution(self.p, order, gstart, N)
            v = q @ self.C
            out[N] = (float(self.w @ v), float(v.min()), v)
        self._cache[key] = out
        return out


# --------------------------------------------------------------------------
# frontier utilities
# --------------------------------------------------------------------------

def nondominated(M, L, tol=1e-12):
    """
    Indices of points not dominated by any other. b dominates a if b is >= a in
    both coordinates and strictly greater in at least one.
    """
    M, L = np.asarray(M, float), np.asarray(L, float)
    o = np.lexsort((-L, -M))                    # M desc, then L desc
    keep, best = [], -np.inf
    for i in o:
        if L[i] > best + tol:
            keep.append(i)
            best = L[i]
    return np.array(sorted(keep), int)


def frontier_F(M, L, taus=TAUS):
    """F(tau) = max{M : L >= tau}; nan where infeasible."""
    M, L = np.asarray(M, float), np.asarray(L, float)
    o = np.argsort(-L)
    Ls, Ms = L[o], M[o]
    run = np.maximum.accumulate(Ms)             # best M among L >= Ls[k]
    out = np.full(taus.size, np.nan)
    k = np.searchsorted(-Ls, -taus, side="right")   # count with L >= tau
    ok = k > 0
    out[ok] = run[k[ok] - 1]
    return out


def refinement_candidates(pairs, alphas, offsets):
    """
    Spec section 4. Alpha midpoints beside nondominated pairs; geometric offset
    midpoints between positive offsets; half the smallest positive offset
    between zero and it. Every new alpha is also added at offset zero.
    """
    alphas = np.asarray(alphas, float)
    offsets = np.asarray(offsets, float)
    pos = offsets[offsets > 0]
    new_a, new_d = set(), set()
    for (a, d) in pairs:
        i = int(np.argmin(np.abs(alphas - a)))
        if i > 0:
            new_a.add(0.5 * (alphas[i - 1] + alphas[i]))
        if i < alphas.size - 1:
            new_a.add(0.5 * (alphas[i] + alphas[i + 1]))
        if d <= 0:
            if pos.size:
                new_d.add(0.5 * pos.min())
        else:
            j = int(np.argmin(np.abs(pos - d)))
            if j > 0:
                new_d.add(float(np.sqrt(pos[j - 1] * pos[j])))
            if j < pos.size - 1:
                new_d.add(float(np.sqrt(pos[j] * pos[j + 1])))
    return sorted(new_a), sorted(new_d)
