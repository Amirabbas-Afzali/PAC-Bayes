"""
Synthetic heterogeneous populations.

Two independent knobs, deliberately separated because they drive different
phenomena:

  rho            how much the types AGREE on the ordering of responses.
                 rho = 1 -> identical orderings (homogeneous), rho = 0 ->
                 independent. Drives the transferability failure.

  scale_spread   dispersion of per-type reward SCALES. This is what separates
                 "average the calibrations" from "calibrate the average":
                 C_avg is invariant to per-type rescaling (calibration kills
                 monotone transforms, InfAlign Lemma 3), rbar is not. With
                 scale_spread = 0 the two aggregates stay close even under
                 disagreement.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from het_core import HetInstance, aggregate_selector


def het_instance(n=12, U=3, rho=0.5, scale_spread=0.0, weights=None,
                 selector="mean", N=4, seed=0, kind="bon", alpha=2.0):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=n)                       # common quality factor
    E = rng.normal(size=(n, U))                  # type-specific taste
    Z = np.sqrt(rho) * g[:, None] + np.sqrt(max(0.0, 1.0 - rho)) * E
    s = np.exp(scale_spread * rng.normal(size=U))
    R = Z * s[None, :]
    w = (rng.dirichlet(np.ones(U) * 5.0) if weights is None
         else np.asarray(weights, float))
    w = w / w.sum()
    p_ref = rng.dirichlet(np.ones(n) * alpha)
    rhat = aggregate_selector(R, w, p_ref, selector)
    return HetInstance(p_ref, R, w, rhat, N, kind)


def majority_minority(n=12, w_min=0.15, anti=0.8, N=4, seed=0,
                      selector="mean", kind="bon", alpha=2.0):
    """
    Two types. The minority's reward is anticorrelated with the majority's,
    with `anti` controlling how strongly. This is the configuration in which
    Best-of-N on a pooled reward model should hurt the minority, and hurt it
    more as N grows.
    """
    rng = np.random.default_rng(seed)
    maj = rng.normal(size=n)
    e = rng.normal(size=n)
    mino = -anti * maj + np.sqrt(max(0.0, 1.0 - anti ** 2)) * e
    R = np.column_stack([maj, mino])
    w = np.array([1.0 - w_min, w_min])
    p_ref = rng.dirichlet(np.ones(n) * alpha)
    rhat = aggregate_selector(R, w, p_ref, selector)
    return HetInstance(p_ref, R, w, rhat, N, kind)


def toy_scale_example():
    """
    The 2-response, 2-type example where reward-averaging and the calibrated
    aggregate disagree completely -- driven entirely by type 1's reward SCALE.

        r1 = (10, 0)   r2 = (0, 1)   uniform p_ref
        rbar  strongly prefers a ;  C_avg is indifferent
    """
    R = np.array([[10.0, 0.0], [0.0, 1.0]])
    w = np.array([0.5, 0.5])
    p_ref = np.array([0.5, 0.5])
    return HetInstance(p_ref, R, w, R @ w, N=1, kind="bon")
