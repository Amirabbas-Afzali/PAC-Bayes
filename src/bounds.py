"""PAC-Bayes compression bounds and held-out validation bounds for losses in [0, 1]."""

import math

import numpy as np
from scipy.optimize import minimize_scalar


def binary_kl(q: float, p: float) -> float:
    """kl(q || p) between Bernoulli distributions, in nats."""
    if q <= 0.0:
        return -math.log(1.0 - p) if p < 1.0 else math.inf
    if q >= 1.0:
        return -math.log(p) if p > 0.0 else math.inf
    if p <= 0.0 or p >= 1.0:
        return math.inf
    return q * math.log(q / p) + (1.0 - q) * math.log((1.0 - q) / (1.0 - p))


def kl_inverse(q: float, c: float, max_iter: int = 100, tol: float = 1e-12) -> float:
    """Largest p in [q, 1] with kl(q || p) <= c, by Newton's method."""
    if c <= 0.0:
        return q
    p = min(q + math.sqrt(c / 2.0), 1.0 - 1e-12)
    for _ in range(max_iter):
        grad = (p - q) / (p * (1.0 - p))
        if abs(grad) < 1e-30:
            break
        p_new = max(q + 1e-15, min(p - (binary_kl(q, p) - c) / grad, 1.0 - 1e-15))
        if abs(p_new - p) < tol:
            p = p_new
            break
        p = p_new
    return min(float(p), 1.0)


def elias_delta_length(n: int) -> int:
    """Bits in the Elias delta code of a positive integer n."""
    k = math.floor(math.log2(n))
    return k + 2 * math.floor(math.log2(k + 1)) + 1


def hypothesis_bits(compression_details: dict, seed: int) -> int:
    """|h|: the shorter of the Brotli and raw streams, a 1-bit flag saying which, and the seed."""
    stream = min(
        compression_details["compressed_bits"], compression_details["raw_stream_bits"]
    )
    return stream + 1 + elias_delta_length(seed)


def kl_upper_bound(h_bits: int) -> float:
    """KL(Q_h || P_Sol) <= (|h| + Elias-delta overhead of |h|) log 2 (Proposition 1)."""
    return (h_bits + elias_delta_length(h_bits)) * math.log(2)


def pac_bayes_bounds(losses, h_bits: int, beta: float) -> dict:
    """Generalised Catoni bound (the paper's) and the alternatives of its appendix."""
    n, r = len(losses), float(np.mean(losses))
    kl = kl_upper_bound(h_bits)
    c = kl + math.log((2 + math.sqrt(2 * n)) / beta)

    def catoni(log_lam):
        lam = math.exp(log_lam)
        return -math.expm1(-(lam * r + c) / n) / -math.expm1(-lam / n)

    def thiemann(lam):
        return r / (1 - lam / 2) + c / (n * lam * (1 - lam / 2))

    bounds = {
        "Catoni": minimize_scalar(
            catoni, bounds=(-5, math.log(n) + 5), method="bounded"
        ).fun,
        "McAllester": r + math.sqrt(c / (2 * n)),
        "Lotfi": r + math.sqrt((kl + math.log(1 / beta)) / (2 * n)),
        "Thiemann": minimize_scalar(
            thiemann, bounds=(1e-5, 1.99), method="bounded"
        ).fun,
        "Rivasplata": r + c / n + math.sqrt(2 * r * c / n + (c / n) ** 2),
    }
    return {
        "n": n,
        "beta": beta,
        "empirical_risk": r,
        "hypothesis_bits": h_bits,
        "kl_nats": kl,
        "bounds": {k: min(1.0, float(v)) for k, v in bounds.items()},
    }


def validation_bounds(losses, beta: float) -> dict:
    """Hoeffding and KL-inversion bounds from a held-out validation set."""
    n, r = len(losses), float(np.mean(losses))
    return {
        "n_val": n,
        "empirical_risk": r,
        "hoeffding": min(1.0, r + math.sqrt(math.log(1 / beta) / (2 * n))),
        "kl_inversion": kl_inverse(r, math.log(1 / beta) / n),
    }
