"""Our own quantiser and codes for any adapter on the proposal's grid w = c q (one global scale).

Lamb et al. quantise LoRA-XS with GPTQ in Hadamard-rotated coordinates and one scale per tensor;
for the divergence-path experiment we put LoRA-XS (or anything) on the single-scale grid of the
proposal instead, so the Gaussian cell code applies as written:

    q = clip(round(w / c), -2^(b-1), 2^(b-1) - 1),   c a positive bfloat16 value.

The scale is chosen from w alone (least squares over a few shrink factors of the absmax scale), so
no data enters the quantiser. The certificate then codes (c, q): ln K + Elias(seed) for the
configuration, ln(#positive bfloat16) for c, and a code for q.

Codes for q, each a valid prefix code fixed before seeing S:
    uniform        u b ln 2 (counting: every grid point equally likely)
    gaussian(kappa) the Gaussian cell code (Lemma 2) with lam = kappa eps / mean_eig(F), mixed over
                   a grid of eps fixed in advance (ln |grid|). kappa = 0 is the isotropic code; kappa
                   > 0 makes complexity grow with the Fisher divergence 1/2 w^T F w from pi_ref.
"""

import math

import numpy as np
import torch

from preference.code_length import PreferenceCode, config_code_nats, scale_code_nats
from preference.occam import occam_bound

SHRINK = np.linspace(0.3, 1.0, 15)
EPS_GRID = np.logspace(-6, 6, 49)


def to_bf16(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float32).to(torch.bfloat16).float())


ZERO_SCALES = [float(torch.tensor(x).to(torch.bfloat16).float()) for x in np.logspace(-6, 0, 25)]


def quantise(w, bits: int) -> tuple[np.ndarray, float]:
    """(q, c): integer codes and the bfloat16 scale minimising |w - c q|^2 over shrunk absmax scales."""
    w = np.asarray(w, dtype=np.float64)
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    amax = float(np.abs(w).max())
    if amax == 0.0:
        return np.zeros(len(w), dtype=np.int64), to_bf16(1.0)
    best = None
    for s in SHRINK:
        c = to_bf16(s * amax / qmax)
        if c <= 0:
            continue
        q = np.clip(np.rint(w / c), qmin, qmax).astype(np.int64)
        err = float(((w - c * q) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, q, c)
    return best[1], best[2]


def certificates(q, c: float, bits: int, F: np.ndarray, emp_risk: float, n: int, delta: float,
                 seed: int, kappas=(0.0, 1.0, 10.0, 100.0), n_configs: int = 1) -> dict:
    """Code lengths (nats) and kl Occam bounds for the hypothesis (c, q) under each code."""
    q = np.asarray(q, dtype=np.int64)
    w = c * q.astype(np.float64)
    u = len(q)
    overhead = config_code_nats(n_configs, seed) + scale_code_nats(1)
    code = PreferenceCode(F)
    mean_eig = max(code.trF / u, 1e-300)
    out = {"uniform": {"code_nats": overhead + u * bits * math.log(2)}}
    zero = not q.any()
    for kappa in kappas:
        # q = 0 is pi_ref whatever the scale, so each code may name it with its best scale
        scales = ZERO_SCALES if zero else [c]
        best = None
        for cc in scales:
            lengths = [code.code_bound(w, cc, e, kappa * e / mean_eig) for e in EPS_GRID]
            i = int(np.argmin(lengths))
            if best is None or lengths[i] < best[0]:
                best = (lengths[i], float(EPS_GRID[i]), cc)
        length, e, cc = best
        # mixture over the eps grid: -ln(1/|G| sum exp(-C)) <= ln|G| + min C
        nats = overhead + math.log(len(EPS_GRID)) + length
        out[f"gauss_k{kappa:g}"] = {
            "code_nats": nats, "eps": e, "lam": kappa * e / mean_eig, "scale": cc,
            "terms": code.terms(w, cc, e, kappa * e / mean_eig),
        }
    for v in out.values():
        v["bound"] = occam_bound(emp_risk, n, v["code_nats"], delta)
    return {"codes": out, "half_wFw": 0.5 * code.quad_F(w), "norm_w": float(np.linalg.norm(w)),
            "u": u, "bits": bits, "scale": c, "q_nonzero": int(np.count_nonzero(q))}
