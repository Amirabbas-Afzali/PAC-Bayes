"""
Synthetic instance families.

The whole story is controlled by ONE structural quantity: whether the
inference-time procedure can distinguish responses that the judge ranks
equally. Two knobs expose it.

  binary_judge_instance   judge r in {0,1} (correctness), selector rhat is a
                          noisy continuous verifier. This is the pass@N / BoN
                          -with-a-verifier setting. Judge resolution is minimal
                          (2 levels), so the CTRL class is maximally restricted.

  graded_instance         judge r has m levels obtained by quantizing a latent
                          quality; selector sees quality + noise. Sweeping m
                          from 2 to n interpolates between "CTRL badly
                          restricted" and "CTRL complete" (m = n => gap 0).
"""

import numpy as np
from scipy.stats import norm

from core import Instance


def realized_auc(inst, hi=None, lo=None):
    """P(rhat_y > rhat_z) for y drawn from a high judge level, z from a low one,
    weighted by p_ref. Measures how well the selector tracks the judge."""
    r, rhat, p = inst.r, inst.rhat, inst.p_ref
    hi = r.max() if hi is None else hi
    lo = r.min() if lo is None else lo
    A, B = np.where(r == hi)[0], np.where(r == lo)[0]
    if len(A) == 0 or len(B) == 0:
        return np.nan
    wa, wb = p[A] / p[A].sum(), p[B] / p[B].sum()
    cmp = (rhat[A][:, None] > rhat[B][None, :]).astype(float) \
        + 0.5 * (rhat[A][:, None] == rhat[B][None, :])
    return float(wa @ cmp @ wb)


def fooler_mass(inst):
    """p_ref mass of BOTTOM-judge-level responses that outrank the median
    top-level response on the selector -- the 'verifier foolers'."""
    r, rhat, p = inst.r, inst.rhat, inst.p_ref
    top, bot = r == r.max(), r == r.min()
    if not top.any() or not bot.any():
        return np.nan
    thresh = np.median(rhat[top])
    return float(p[bot & (rhat > thresh)].sum())


def binary_judge_instance(n=12, frac_correct=0.4, auc=0.80, N=4,
                          seed=0, kind="bon", dirichlet_alpha=2.0):
    rng = np.random.default_rng(seed)
    n_c = int(np.clip(round(n * frac_correct), 1, n - 1))
    r = np.zeros(n)
    r[:n_c] = 1.0
    d = 8.0 if auc >= 0.999 else np.sqrt(2.0) * norm.ppf(auc)
    rhat = rng.normal(size=n) + d * r
    p_ref = rng.dirichlet(np.ones(n) * dirichlet_alpha)
    return Instance(p_ref, r, rhat, N, kind)


def graded_instance(n=12, m_levels=2, verifier_noise=0.6, N=4,
                    seed=0, kind="bon", dirichlet_alpha=2.0):
    rng = np.random.default_rng(seed)
    quality = rng.normal(size=n)
    ranks = np.argsort(np.argsort(quality))
    r = np.floor(ranks * m_levels / n).astype(float)
    rhat = quality + verifier_noise * rng.normal(size=n)
    p_ref = rng.dirichlet(np.ones(n) * dirichlet_alpha)
    return Instance(p_ref, r, rhat, N, kind)


def calibrated_control(n=12, m_levels=3, N=4, seed=0, kind="bon"):
    """rhat == r exactly: a calibrated procedure. Gap must be 0."""
    rng = np.random.default_rng(seed)
    r = rng.integers(0, m_levels, n).astype(float)
    p_ref = rng.dirichlet(np.ones(n) * 2.0)
    return Instance(p_ref, r, r.copy(), N, kind)


def pass_rate(inst, p):
    """E[r] under the inference-time policy. For binary r this is pass@N."""
    from core import selection_policy
    piT = selection_policy(p, inst.gid, inst.m_sel, inst.N, inst.kind)
    return float(piT @ inst.r)
