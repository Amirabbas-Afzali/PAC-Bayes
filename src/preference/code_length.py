"""The preference-shaped Gaussian code over quantised adapters w = c q (Sections 3-5 of the proposal).

Prior on the grid: pi(q | c) = mass of N(0, Omega^{-1}) on cell_c(q) = c (q + [-1/2, 1/2)^u),
with Omega = eps I + lam F. The certificate uses the closed-form upper bound of Lemma 2,

    -ln pi(q | c) <= u ln(1/c) + 1/2 ln det(2 pi Omega^{-1}) + 1/2 w^T Omega w + c^2/24 tr(Omega),

and a uniform mixture over a finite grid of (eps, lam) fixed in advance. All lengths are in nats.

The cell width c may also be a vector (one scale per unit, as in LoRA-T without a global scale):
the cell is then w + diag(c) [-1/2, 1/2)^u and the same Jensen argument gives
    sum_i ln(1/c_i) + 1/2 ln det(2 pi Omega^{-1}) + 1/2 w^T Omega w + 1/24 sum_i c_i^2 Omega_ii.
"""

import math

import numpy as np
from scipy.special import logsumexp

LOG_2PI = math.log(2 * math.pi)


class PreferenceCode:
    """Gaussian codes N(0, (eps I + lam F)^{-1}) for one Fisher F (any symmetric PSD matrix)."""

    def __init__(self, F: np.ndarray):
        F = np.asarray(F, dtype=np.float64)
        if F.ndim != 2 or F.shape[0] != F.shape[1]:
            raise ValueError("F must be square")
        self.F = (F + F.T) / 2
        phi, self.V = np.linalg.eigh(self.F)
        if phi.min() < -1e-8 * max(1.0, abs(phi).max()):
            raise ValueError(f"F is not PSD: smallest eigenvalue {phi.min():.3e}")
        self.phi = np.clip(phi, 0.0, None)
        self._V2 = self.V**2  # diag(Omega^{-1}) = V^2 @ (1 / (eps + lam phi))
        self.u = F.shape[0]
        self.trF = float(self.phi.sum())

    def quad_F(self, w) -> float:
        """w^T F w, i.e. twice the mean behavioural KL to second order (Lemma 1)."""
        w = np.asarray(w, np.float64)
        return float(w @ self.F @ w)

    def rho(self, w) -> float:
        """Rayleigh quotient w^T F w / |w|^2 of Proposition 1."""
        w = np.asarray(w, np.float64)
        return self.quad_F(w) / float(w @ w)

    def _widths(self, c) -> np.ndarray:
        c = np.broadcast_to(np.asarray(c, np.float64), (self.u,))
        if (c <= 0).any():
            raise ValueError("cell widths must be positive")
        return c

    def terms(self, w, c, eps: float, lam: float) -> dict:
        """The pieces of Lemma 2's bound (and Lemma 3's reading of them), in nats."""
        if eps <= 0 or lam < 0:
            raise ValueError("need eps > 0, lam >= 0")
        c = self._widths(c)
        w = np.asarray(w, np.float64)
        prec = eps + lam * self.phi  # eigenvalues of Omega
        return {
            "weight_norm": 0.5 * eps * float(w @ w),
            "preference": 0.5 * lam * self.quad_F(w),
            "prior_volume": -0.5 * float(np.log(prec).sum()),
            "constant": float(np.log(1.0 / c).sum()) + 0.5 * self.u * LOG_2PI,
            "cell_spread": float((c * c * (eps + lam * np.diag(self.F))).sum()) / 24.0,
        }

    def lemma2_bound(self, w, c, eps: float, lam: float) -> float:
        """Lemma 2: an upper bound on -ln pi(q | c) for w = c q, in nats. Tight when the cell is
        small against the prior, c^2 (eps + lam phi_i) << 1; loose when the prior is narrower."""
        return float(sum(self.terms(w, c, eps, lam).values()))

    def sidak_bound(self, w, c, eps: float, lam: float) -> float:
        """A second upper bound on -ln pi(q | c), tight when the prior is narrower than the cell.

        With B = the cell centred at 0 (a symmetric box) and X ~ N(0, Omega^{-1}):
          shift:  P(X in w + B) >= exp(-1/2 w^T Omega w) P(X in B)   (Cameron-Martin; B symmetric,
                  so E[x^T Omega w | B] = 0, then Jensen)
          Sidak:  P(X in B) >= prod_i P(|X_i| <= c_i / 2)            (centred Gaussian, slabs)
        so -ln pi <= 1/2 w^T Omega w + sum_i -ln erf(c_i / (2 sqrt(2) sigma_i)), sigma_i^2 =
        (Omega^{-1})_ii. A direction where the prior is narrow costs ~0 instead of c^2 lam phi / 24.
        """
        if eps <= 0 or lam < 0:
            raise ValueError("need eps > 0, lam >= 0")
        from scipy.special import erf, erfc

        c = self._widths(c)
        w = np.asarray(w, np.float64)
        prec = eps + lam * self.phi
        sigma = np.sqrt(self._V2 @ (1.0 / prec))
        z = c / (2.0 * np.sqrt(2.0) * sigma)
        small = z < 3.0
        nll = np.empty_like(z)
        nll[small] = -np.log(erf(z[small]))
        nll[~small] = -np.log1p(-erfc(z[~small]))
        return float(0.5 * eps * (w @ w) + 0.5 * lam * self.quad_F(w) + nll.sum())

    def code_bound(self, w, c, eps: float, lam: float) -> float:
        """An upper bound on -ln pi(q | c): the smaller of Lemma 2 and the shift-Sidak bound."""
        return min(self.lemma2_bound(w, c, eps, lam), self.sidak_bound(w, c, eps, lam))

    def grid_code_bound(self, w, c, grid) -> tuple[float, tuple[float, float]]:
        """Bound on -ln of the uniform grid mixture, and the grid point that dominates it.

        Each component satisfies pi_g >= exp(-C_g), so the mixture is at least
        (1/|G|) sum_g exp(-C_g) and -ln(mixture) <= ln|G| - logsumexp(-C_g) <= ln|G| + min_g C_g.
        """
        C = np.array([self.code_bound(w, c, e, l) for e, l in grid])
        return float(math.log(len(grid)) - logsumexp(-C)), tuple(grid[int(C.argmin())])

    def best_isotropic(self, w, c) -> tuple[float, float]:
        """(eps, Lemma 2 bound) minimising Lemma 2 at lam = 0: eps = u / (|w|^2 + sum c_i^2/12), closed form."""
        w = np.asarray(w, np.float64)
        eps = self.u / (float(w @ w) + float((self._widths(c) ** 2).sum()) / 12.0)
        return eps, self.lemma2_bound(w, c, eps, 0.0)

    def best_continuous(self, w, c) -> tuple[float, float, float]:
        """(eps, lam, Lemma 2 bound) minimising Lemma 2 over eps > 0, lam >= 0 (Proposition 1's
        quantity). For interpretation only:
        a certificate must use a grid fixed in advance (grid_code_bound)."""
        from scipy.optimize import minimize

        eps0, _ = self.best_isotropic(w, c)
        scale = self.trF / self.u if self.trF > 0 else 1.0
        f = lambda z: self.lemma2_bound(w, c, math.exp(z[0]), math.exp(z[1]) / scale)
        best = (eps0, 0.0, self.lemma2_bound(w, c, eps0, 0.0))
        for z1 in np.linspace(-10, 10, 11) + math.log(eps0):
            r = minimize(f, [math.log(eps0), z1], method="Nelder-Mead",
                         options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000))
            if r.fun < best[2]:
                best = (math.exp(r.x[0]), math.exp(r.x[1]) / scale, float(r.fun))
        return best


def default_grid(F: np.ndarray, n_eps: int = 49, n_lam: int = 40) -> list[tuple[float, float]]:
    """A grid fixed before seeing S: eps over 10^-6..10^6 and lam over {0} U 10^-4..10^6 / mean eig(F).

    lam is scaled by F's mean eigenvalue, which depends only on X_cal and pi_ref, never on S.
    """
    mean_eig = max(float(np.trace(F)) / F.shape[0], 1e-300)
    eps = np.logspace(-6, 6, n_eps)
    lam = np.concatenate([[0.0], np.logspace(-4, 6, n_lam - 1) / mean_eig])
    return [(float(e), float(l)) for e in eps for l in lam]


def exact_cell_neglog_mass(q, c, Omega: np.ndarray) -> float:
    """-ln of the exact Gaussian mass on cell_c(q), by scipy's box CDF. For tests, u <= 3."""
    from scipy.stats import multivariate_normal

    q = np.asarray(q, np.float64)
    c = np.asarray(c, np.float64)
    cov = np.linalg.inv(Omega)
    lo, hi = c * (q - 0.5), c * (q + 0.5)
    mass = multivariate_normal(mean=np.zeros(len(q)), cov=cov).cdf(hi, lower_limit=lo)
    return -math.log(mass)


def elias_delta_bits(n: int) -> int:
    """Bits of the Elias delta code of a positive integer (as in Lamb et al.'s bounds.py)."""
    k = math.floor(math.log2(n))
    return k + 2 * math.floor(math.log2(k + 1)) + 1


N_POSITIVE_BF16 = 0x7F7F  # positive finite bfloat16 values: 0x0001 ... 0x7F7F


def scale_code_nats(n_scales: int = 1) -> float:
    """-ln pi_c(c): uniform over positive finite bfloat16 values, per scale."""
    return n_scales * math.log(N_POSITIVE_BF16)


def config_code_nats(n_configs: int, seed: int) -> float:
    """-ln of the configuration code: uniform over n_configs choices fixed in advance, plus the
    seed (which fixes the frozen frame and projections) in Elias delta, as Lamb et al. code it."""
    return math.log(n_configs) + elias_delta_bits(seed) * math.log(2)
