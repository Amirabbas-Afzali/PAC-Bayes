"""Code fewer coordinates: certify an adapter projected onto k directions fixed before seeing S.

The hypothesis is w_hat = B z_hat, where B (u x k, orthonormal columns) is chosen from the calibration
Fisher F (or at random), and z_hat = s * q is B^T w quantised with one step per direction:

    y = (B^T w) / g,   (q, c) = quantise(y, b)  (single bfloat16 scale c),   s = c g,   z_hat = s q.

Kinds of B and g (all data-independent; the Fisher comes from unlabelled X_cal):
    fisher_scaled   B = top-k eigenvectors of F, g_i = (phi_i / phi_1)^(-1/2): steps shrink where the
                    verdicts are sensitive, so each direction costs about the same behavioural error
                    1/2 phi_i s_i^2 (reverse water-filling with the Fisher as the distortion).
    fisher_sqrt     the same B, g_i = (phi_i / phi_1)^(-1/4): halfway (in log) between the two, so
                    weaker directions get finer steps than fisher_scaled gives them.
    fisher_uniform  the same B, g = 1: isolates the choice of directions from the step shapes.
    random_uniform  B = a seeded random orthonormal k-frame, g = 1: the simplicity baseline (an
                    intrinsic-dimension / subspace code that ignores the Fisher).
The code for q is the Gaussian cell code in the projected coordinates (F_k = B^T F B, widths s), so
the comparison between kinds is at equal code machinery.
"""

import math

import numpy as np
from scipy.special import logsumexp

from preference.code_length import PreferenceCode, config_code_nats, default_grid, scale_code_nats
from preference.occam import occam_bound
from preference.single_scale import EPS_GRID, quantise

KINDS = ("fisher_scaled", "fisher_sqrt", "fisher_uniform", "random_uniform")
PHI_FLOOR = 1e-8  # relative to the top eigenvalue, so g stays finite in flat directions


def fisher_eig(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending, clipped at 0) and eigenvectors of the symmetric F."""
    phi, V = np.linalg.eigh((F + F.T) / 2)
    return np.clip(phi[::-1], 0.0, None), V[:, ::-1]


def frame(kind: str, k: int, phi: np.ndarray, V: np.ndarray, seed: int = 0):
    """(B, g) for one kind: B is u x k with orthonormal columns, g the per-direction step shape."""
    u = V.shape[0]
    if not 1 <= k <= u:
        raise ValueError(f"k must be in [1, {u}], got {k}")
    if kind.startswith("fisher"):
        B = V[:, :k].copy()
        top = max(phi[0], 1e-300)
        ratio = np.maximum(phi[:k] / top, PHI_FLOOR)
        if kind == "fisher_scaled":
            g = ratio ** -0.5
        elif kind == "fisher_sqrt":
            g = ratio ** -0.25
        elif kind == "fisher_uniform":
            g = np.ones(k)
        else:
            raise ValueError(f"unknown kind {kind}")
    elif kind == "random_uniform":
        G = np.random.default_rng(seed).standard_normal((u, k))
        B, R = np.linalg.qr(G)
        B = B * np.sign(np.diag(R))  # a unique Q (Haar-distributed)
        g = np.ones(k)
    else:
        raise ValueError(f"unknown kind {kind}")
    return B, g


def project_quantise(w: np.ndarray, B: np.ndarray, g: np.ndarray, bits: int):
    """(q, c, widths s, w_hat) for w projected on B and quantised with steps s = c g."""
    z = B.T @ np.asarray(w, np.float64)
    q, c = quantise(z / g, bits)
    s = c * g
    w_hat = B @ (s * q)
    return q, c, s, w_hat


def code_lengths(q, s, F_k: np.ndarray, bits: int, menu_size: int, seed: int) -> dict:
    """Code lengths (nats) of the projected hypothesis: overhead + code for q.

    overhead = ln(menu_size) + Elias(seed) (which (kind, k, bits[, frame seed]) was used, fixed in
    advance) + ln(#positive bfloat16) for c. Codes for q: 'uniform' (k b ln 2), 'iso' (Gaussian cell
    code, lambda = 0, mixed over EPS_GRID) and 'pref' (Gaussian cell code mixed over default_grid(F_k)).
    The widths s are fixed by (c, g), so they cost nothing beyond c.
    """
    q = np.asarray(q, np.int64)
    k = len(q)
    overhead = config_code_nats(menu_size, seed) + scale_code_nats(1)
    out = {"overhead": overhead, "uniform": overhead + k * bits * math.log(2)}
    if not q.any():  # pi_ref: the cell of 0 under a narrow prior costs ~0 nats
        code = PreferenceCode(F_k)
        w = np.zeros(k)
        out["iso"] = overhead + math.log(len(EPS_GRID)) + min(
            code.code_bound(w, s, e, 0.0) for e in EPS_GRID)
        out["pref"] = out["iso"]
        return out
    code = PreferenceCode(F_k)
    w = s * q
    iso = np.array([code.code_bound(w, s, e, 0.0) for e in EPS_GRID])
    out["iso"] = overhead + math.log(len(iso)) - float(logsumexp(-iso))
    grid = default_grid(F_k)
    pref = np.array([code.code_bound(w, s, e, l) for e, l in grid])
    out["pref"] = overhead + math.log(len(pref)) - float(logsumexp(-pref))
    return out


def menu(u: int, ks, kinds, bits_list, random_seeds) -> list[dict]:
    """Every configuration the certificate may pick from, fixed before seeing S."""
    items = []
    for bits in bits_list:
        for k in ks:
            if k > u:
                continue
            for kind in kinds:
                seeds = random_seeds if kind == "random_uniform" else [0]
                for fs in seeds:
                    items.append({"kind": kind, "k": int(k), "bits": int(bits), "frame_seed": int(fs)})
    return items


def default_ks(u: int) -> list[int]:
    ks = [k for k in (4, 8, 16, 32, 64, 128, 256, 512, 1024) if k < u]
    return ks + [u]


def certify(emp: float, n: int, codes: dict, delta: float) -> dict:
    return {name: occam_bound(emp, n, codes[name], delta) for name in ("uniform", "iso", "pref")}
