"""The kl-inverse Occam bound (7) for a point-mass posterior on a countable hypothesis set.

With probability >= 1 - delta over S, for every hypothesis h at once,
    kl(R_hat(h) || R(h)) <= (-ln pi(h) + ln(1/delta)) / n,
for any loss in [0, 1] (Chernoff-Hoeffding for bounded i.i.d. losses, union-weighted by pi).
Replacing -ln pi(h) by an upper bound keeps it valid because kl^{-1}(q, .) is non-decreasing.
"""

import math


def binary_kl(q: float, p: float) -> float:
    """kl(q || p) in nats, with 0 ln 0 = 0."""
    out = 0.0
    if q > 0:
        out += q * math.log(q / p) if p > 0 else math.inf
    if q < 1:
        out += (1 - q) * math.log((1 - q) / (1 - p)) if p < 1 else math.inf
    return out


def kl_inverse(q: float, budget: float, tol: float = 1e-12) -> float:
    """sup{p in [q, 1] : kl(q || p) <= budget}, by bisection (monotone, so always correct)."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if budget <= 0:
        return q
    lo, hi = q, 1.0  # kl(q || p) is increasing on [q, 1) and infinite at p = 1 when q < 1
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if binary_kl(q, mid) <= budget:
            lo = mid
        else:
            hi = mid
    return hi  # hi is the conservative end of the bracket


def occam_bound(empirical_risk: float, n: int, code_nats: float, delta: float) -> float:
    """Bound (7): kl^{-1}(R_hat, (C + ln(1/delta)) / n)."""
    return kl_inverse(empirical_risk, (code_nats + math.log(1.0 / delta)) / n)
