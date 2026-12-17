"""Code the behavioural change of an adapter in Fisher-whitened coordinates.

In the eigenbasis of the calibration Fisher F = V diag(phi) V^T, the whitened coordinates of an
adapter w are y_i = sqrt(phi_i) v_i^T w, so that (Lemma 1)

    1/2 ||y||^2 = 1/2 w^T F w  ~  KL(pi_ref || pi_w)      (to second order).

Euclidean length in y is behavioural divergence. The hypothesis keeps the top-k directions and rounds
y to a cubic grid of side s, the behavioural resolution (one step along any direction changes the
local KL by about s^2 / 2):

    q_i = round(y_i / s)  (unbounded integers),   w_hat = sum_{i<=k} (s q_i / sqrt(phi_i)) v_i.

Directions whose behavioural move is below the resolution round to 0 ("reverse water-filling").
The code for q is exact, not a bound: a product prior over coordinates,

    P(q_i) = pi0 [q_i = 0] + (1 - pi0) G_eps(q_i),   G_eps(q) = mass of N(0, 1/eps) on [s(q - 1/2), s(q + 1/2)],

which sums to 1 (Kraft), mixed uniformly over a grid of (eps, pi0) fixed in advance. Its length is
about (eps/2) ||s q||^2 (= eps x the local KL of w_hat) plus the cost of naming each coordinate's
level and which coordinates are non-zero.
"""

import math

import numpy as np
from scipy.special import log_ndtr, logsumexp

from preference.code_length import config_code_nats

EPS_GRID = np.logspace(-3, 5, 33)
PI0_GRID = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995)
PHI_FLOOR = 1e-10  # relative to phi_1: below it a direction is treated as flat (y = 0)


def whiten_frame(F: np.ndarray, k: int, gamma: float = 0.5):
    """(V_k, phi_k^gamma) for the top-k Fisher directions; flat directions get 0.

    gamma = 1/2 is the local-KL metric (1/2 ||y||^2 = 1/2 w^T F w); smaller gamma gives weaker
    directions finer steps relative to the local metric (gamma = 1/4: the projection's step shape).
    """
    phi, V = np.linalg.eigh((F + F.T) / 2)
    phi, V = np.clip(phi[::-1], 0, None), V[:, ::-1]
    if not 1 <= k <= len(phi):
        raise ValueError(f"k must be in [1, {len(phi)}], got {k}")
    root = phi[:k] ** gamma
    root[phi[:k] < PHI_FLOOR * max(phi[0], 1e-300)] = 0.0
    return V[:, :k].copy(), root


def white_quantise(w: np.ndarray, Vk: np.ndarray, root: np.ndarray, s: float):
    """(q, y, w_hat): whitened coordinates y of w, their grid indices q at resolution s, and the
    adapter w_hat they describe."""
    z = Vk.T @ np.asarray(w, np.float64)
    y = root * z
    q = np.rint(y / s).astype(np.int64)
    q[root == 0] = 0
    z_hat = np.divide(s * q, root, out=np.zeros_like(z), where=root > 0)
    return q, y, Vk @ z_hat


def log_cell_mass(q: np.ndarray, s: float, eps) -> np.ndarray:
    """ln G_eps(q): exact log-mass of N(0, 1/eps) on each cell [s(q - 1/2), s(q + 1/2)].
    eps may be a scalar or one precision per coordinate."""
    se = np.sqrt(eps)
    a, b = se * s * (q - 0.5), se * s * (q + 0.5)
    flip = a > 0  # use the upper tail for positive cells, for accuracy
    a2, b2 = np.where(flip, -b, a), np.where(flip, -a, b)
    lb, la = log_ndtr(b2), log_ndtr(a2)
    return lb + np.log1p(-np.exp(np.minimum(la - lb, -1e-300)))


def q_code(q: np.ndarray, s: float) -> dict:
    """Exact code length (nats) of q under the (eps, pi0)-mixture prior, and its parts at the best
    grid point: 'kl_term' = (eps/2) ||s q||^2, the rest = naming levels and the zero pattern."""
    q = np.asarray(q, np.int64)
    nz = q != 0
    lens, best = [], None
    for eps in EPS_GRID:
        lg = log_cell_mass(q, s, eps)
        for pi0 in PI0_GRID:
            if pi0 == 0.0:
                c = -float(lg.sum())
            else:
                l_nz = math.log1p(-pi0) + lg[nz]
                l_z = np.logaddexp(math.log(pi0), math.log1p(-pi0) + lg[~nz])
                c = -float(l_nz.sum() + l_z.sum())
            lens.append(c)
            if best is None or c < best[0]:
                best = (c, eps, pi0)
    lens = np.array(lens)
    total = math.log(len(lens)) - float(logsumexp(-lens))
    c, eps, pi0 = best
    kl_term = 0.5 * eps * float(np.sum((s * q) ** 2))
    return {"nats": total, "grid": total - c, "eps": eps, "pi0": pi0, "kl_term": kl_term,
            "rest": c - kl_term, "nonzero": int(nz.sum())}


def code_length(q: np.ndarray, s: float, menu_size: int, seed: int) -> dict:
    """Total code length: which (k, s) from the menu, the seed, and q."""
    qc = q_code(q, s)
    overhead = config_code_nats(menu_size, seed)
    return {**qc, "overhead": overhead, "total": overhead + qc["nats"]}


S_GRID = tuple(float(x) for x in np.logspace(-2.5, -0.5, 9))  # resolution: KL per step ~ s^2/2

# ---- v2: finer resolution grid, a family of metrics, and a rank-ordered prior ------------------
S_GRID_FINE = tuple(float(x) for x in np.logspace(-3.5, 0.5, 33))
GAMMAS = (0.5, 0.375, 0.25)
BETA_GRID = (0.5, 1.0, 1.5, 2.0, 3.0)  # rank prior: Var(y_i) = i^(-beta) / eps, i = 1, 2, ...


def q_code_v2(q: np.ndarray, s: float) -> dict:
    """Exact code length of q under a uniform mixture of two prior families, both product priors
    over coordinates (so each sums to 1):
      spike-and-slab:  P(q_i) = pi0 [q_i = 0] + (1 - pi0) G_eps(q_i)        over EPS_GRID x PI0_GRID
      rank-ordered:    P(q_i) = G_{eps i^beta}(q_i), i = rank of direction i  over EPS_GRID x BETA_GRID
    The rank-ordered prior expects behavioural change to shrink down the Fisher spectrum, so zeros
    in the tail are nearly free and no hard cut k is needed."""
    q = np.asarray(q, np.int64)
    nz = q != 0
    ranks = np.arange(1, len(q) + 1, dtype=np.float64)
    lens, best = [], None
    for eps in EPS_GRID:
        lg = log_cell_mass(q, s, eps)
        for pi0 in PI0_GRID:
            if pi0 == 0.0:
                c = -float(lg.sum())
            else:
                c = -float((math.log1p(-pi0) + lg[nz]).sum()
                           + np.logaddexp(math.log(pi0), math.log1p(-pi0) + lg[~nz]).sum())
            lens.append(c)
            if best is None or c < best[0]:
                best = (c, "spike", eps, pi0)
        for beta in BETA_GRID:
            c = -float(log_cell_mass(q, s, eps * ranks ** beta).sum())
            lens.append(c)
            if c < best[0]:
                best = (c, "rank", eps, beta)
    lens = np.array(lens)
    total = math.log(len(lens)) - float(logsumexp(-lens))
    c, fam, eps, par = best
    if fam == "rank":
        kl_term = 0.5 * eps * float(np.sum(ranks ** par * (s * q) ** 2))
    else:
        kl_term = 0.5 * eps * float(np.sum((s * q) ** 2))
    return {"nats": total, "grid": total - c, "family": fam, "eps": eps, "param": par,
            "kl_term": kl_term, "rest": c - kl_term, "nonzero": int(nz.sum())}


def code_length_v2(q: np.ndarray, s: float, menu_size: int, seed: int) -> dict:
    qc = q_code_v2(q, s)
    overhead = config_code_nats(menu_size, seed)
    return {**qc, "overhead": overhead, "total": overhead + qc["nats"]}


# ---- v3: per-direction resolution from verdict-flip sensitivity on the calibration prompts -----
KAPPAS = (0.0, 0.5, 1.0)


def flip_sensitivity(Vk: np.ndarray, G_cal: np.ndarray, l0: np.ndarray, h: float = 1.0) -> np.ndarray:
    """sigma_i = mean_x k(l0(x)) |g_x^T v_i|: how fast moving along v_i changes the verdict log-odds
    of calibration prompts near pi_ref's decision boundary (k(l) = exp(-l^2 / 2h^2)). Built from
    pi_ref and the unlabelled calibration prompts only, so a prior may depend on it."""
    k = np.exp(-0.5 * (np.asarray(l0, np.float64) / h) ** 2)
    return (k[:, None] * np.abs(np.asarray(G_cal, np.float64) @ Vk)).mean(0)


def step_profile(s: float, sigma: np.ndarray, root: np.ndarray, kappa: float):
    """Resolution per whitened coordinate: s * (sigma_bar / sigma_i)^kappa, sigma_bar the geometric
    mean over non-flat directions. kappa = 0 is the common resolution s (v2): finer steps where a
    move flips verdicts quickly, coarser where it barely matters."""
    if kappa == 0:
        return s
    ok = root > 0
    sig = np.maximum(np.asarray(sigma, np.float64), 1e-6 * float(sigma[ok].max()))
    gm = float(np.exp(np.mean(np.log(sig[ok]))))
    return s * (gm / sig) ** kappa

