"""The Gaussian cell code: Lemma 2, Kraft, the tilted normaliser, Lemma 3, Proposition 1, the grid,
and the Occam bound (7)."""

import itertools
import math

import numpy as np
import pytest

from preference.code_length import (
    LOG_2PI,
    PreferenceCode,
    default_grid,
    exact_cell_neglog_mass,
)
from preference.occam import binary_kl, kl_inverse, occam_bound


def random_psd(u, rng, rank=None, scale=1.0):
    A = rng.standard_normal((u, rank or u))
    return scale * A @ A.T / (rank or u)


@pytest.mark.parametrize("u", [1, 2, 3])
def test_lemma2_upper_bounds_the_exact_cell_mass(u):
    rng = np.random.default_rng(u)
    for _ in range(30):
        code = PreferenceCode(random_psd(u, rng, rank=max(1, u - 1)))
        eps, lam = 10 ** rng.uniform(-1, 1), 10 ** rng.uniform(-1, 1.5)
        c = 10 ** rng.uniform(-1.5, 0)
        q = rng.integers(-3, 4, u)
        w = c * q
        Omega = eps * np.eye(u) + lam * code.F
        exact = exact_cell_neglog_mass(q, c, Omega)
        bound = code.code_bound(w, c, eps, lam)
        assert bound >= exact - 1e-6, (bound, exact)


@pytest.mark.parametrize("u", [2, 3])
def test_lemma2_with_one_width_per_coordinate(u):
    """The per-unit-scale version (LoRA-T without a global scale) is also an upper bound."""
    rng = np.random.default_rng(10 + u)
    for _ in range(30):
        code = PreferenceCode(random_psd(u, rng))
        eps, lam = 10 ** rng.uniform(-1, 1), 10 ** rng.uniform(-1, 1.5)
        c = 10 ** rng.uniform(-1.5, 0, u)
        q = rng.integers(-3, 4, u)
        exact = exact_cell_neglog_mass(q, c, eps * np.eye(u) + lam * code.F)
        assert code.code_bound(c * q, c, eps, lam) >= exact - 1e-6
    # a constant vector equals the scalar
    assert abs(code.code_bound(0.1 * q, np.full(u, 0.1), eps, lam)
               - code.code_bound(0.1 * q, 0.1, eps, lam)) < 1e-12


def test_lemma2_slack_vanishes_for_small_cells():
    """Slack is the Jensen gap, small when c^2 (eps + lam phi_i) << 1."""
    rng = np.random.default_rng(0)
    code = PreferenceCode(random_psd(2, rng))
    eps, lam, w_target = 1.0, 2.0, np.array([0.3, -0.5])
    gaps = []
    for c in [0.3, 0.1, 0.03, 0.01]:
        q = np.round(w_target / c)
        gaps.append(code.lemma2_bound(c * q, c, eps, lam)
                    - exact_cell_neglog_mass(q, c, eps * np.eye(2) + lam * code.F))
    assert all(g >= -1e-7 for g in gaps)
    assert gaps[-1] < 1e-4 and gaps[-1] < gaps[0] / 100, gaps


def test_kraft_cell_masses_sum_to_at_most_one():
    rng = np.random.default_rng(1)
    code = PreferenceCode(random_psd(2, rng))
    Omega = 3.0 * np.eye(2) + code.F
    for bits, c in [(2, 0.5), (3, 0.4), (4, 0.3)]:
        r = range(-(1 << (bits - 1)), 1 << (bits - 1))
        total = sum(math.exp(-exact_cell_neglog_mass(np.array(q), c, Omega))
                    for q in itertools.product(r, r))
        assert total <= 1 + 1e-9
    # a box covering the Gaussian holds (almost) all its mass
    assert total > 0.99


def test_tilted_prior_normaliser():
    """N(0, Omega^-1) = P0 exp(-lam/2 w^T F w) / Z with Z = det(I + lam/eps F)^(-1/2) <= 1."""
    rng = np.random.default_rng(2)
    u, eps, lam = 4, 0.7, 1.3
    F = random_psd(u, rng, rank=2)
    w = rng.standard_normal((400_000, u)) / math.sqrt(eps)  # samples of P0 = N(0, I/eps)
    Z_mc = np.exp(-0.5 * lam * np.einsum("ni,ij,nj->n", w, F, w)).mean()
    Z = np.linalg.det(np.eye(u) + lam / eps * F) ** -0.5
    assert Z <= 1 and abs(Z_mc - Z) < 3e-3
    # and the densities agree pointwise
    x = rng.standard_normal(u)
    Omega = eps * np.eye(u) + lam * F
    log_gauss = 0.5 * np.linalg.slogdet(Omega)[1] - 0.5 * u * LOG_2PI - 0.5 * x @ Omega @ x
    log_tilt = (0.5 * u * math.log(eps) - 0.5 * u * LOG_2PI - 0.5 * eps * x @ x
                - 0.5 * lam * x @ F @ x - math.log(Z))
    assert abs(log_gauss - log_tilt) < 1e-10


def test_lemma3_decomposition_is_the_bound_minus_cell_spread():
    rng = np.random.default_rng(3)
    code = PreferenceCode(random_psd(5, rng))
    w, c, eps, lam = rng.standard_normal(5), 1e-3, 0.8, 1.7
    t = code.terms(w, c, eps, lam)
    lemma3 = t["weight_norm"] + t["preference"] + t["prior_volume"] + t["constant"]
    assert abs(code.lemma2_bound(w, c, eps, lam) - lemma3 - t["cell_spread"]) < 1e-12
    assert t["cell_spread"] < 1e-5
    # preference term is lam/2 w^T F w and the volume is -1/2 sum ln(eps + lam phi)
    assert abs(t["preference"] - 0.5 * lam * w @ code.F @ w) < 1e-12
    assert abs(t["prior_volume"] + 0.5 * np.linalg.slogdet(eps * np.eye(5) + lam * code.F)[1]) < 1e-10


def test_best_isotropic_is_the_minimiser():
    rng = np.random.default_rng(4)
    code = PreferenceCode(random_psd(6, rng))
    w, c = rng.standard_normal(6) * 0.2, 0.05
    eps, val = code.best_isotropic(w, c)
    for f in [0.5, 0.9, 1.1, 2.0]:
        assert code.code_bound(w, c, eps * f, 0.0) > val


@pytest.mark.parametrize("seed", range(12))
def test_proposition1_criterion(seed):
    """The preference helps iff rho(w) < tr(F)/u, for Lemma 2's bound (its c^2 terms cancel)."""
    rng = np.random.default_rng(seed)
    u = 6
    code = PreferenceCode(random_psd(u, rng, rank=3))
    phi, V = np.linalg.eigh(code.F)
    # w mostly along low (or high) Fisher directions, so both sides of the criterion occur
    weights_ = rng.uniform(0, 1, u) * (np.exp(-phi) if seed % 2 else phi)
    w = 0.3 * V @ (weights_ * rng.choice([-1, 1], u))
    c = 0.02
    rho, threshold = code.rho(w), code.trF / u
    _, iso = code.best_isotropic(w, c)
    _, lam, best = code.best_continuous(w, c)
    if rho < 0.97 * threshold:
        assert best < iso - 1e-9 and lam > 0, (rho, threshold, best, iso)
    elif rho > 1.03 * threshold:
        assert best > iso - 1e-7, (rho, threshold, best, iso)


def test_grid_mixture_costs_at_most_log_grid():
    rng = np.random.default_rng(5)
    code = PreferenceCode(random_psd(4, rng))
    w, c = rng.standard_normal(4) * 0.1, 0.01
    grid = default_grid(code.F)
    mix, (e, l) = code.grid_code_bound(w, c, grid)
    best = min(code.code_bound(w, c, ee, ll) for ee, ll in grid)
    assert best - 1e-9 <= mix <= best + math.log(len(grid)) + 1e-9
    assert abs(code.code_bound(w, c, e, l) - best) < 1e-12
    assert any(ll == 0.0 for _, ll in grid)  # the no-preference code is in the grid


def test_kl_inverse():
    from bounds import kl_inverse as lamb_kl_inverse

    for q in [0.0, 0.01, 0.1, 0.3, 0.7]:
        for budget in [1e-4, 1e-2, 0.1, 0.5, 10.0]:
            p = kl_inverse(q, budget)
            assert q <= p <= 1
            if p < 1:
                # p is the conservative end of a bracket of width <= 1e-12 around the inverse
                assert binary_kl(q, p - 2e-12) <= budget <= binary_kl(q, p)
                assert abs(p - lamb_kl_inverse(q, budget)) < 1e-6  # Lamb's Newton iteration
    assert kl_inverse(1.0, 0.3) == 1.0


def test_occam_bound_coverage():
    """Monte Carlo: over a countable class with prior pi, P(some h violates (7)) <= delta."""
    rng = np.random.default_rng(6)
    n, delta, H = 200, 0.1, 50
    risks = rng.uniform(0.05, 0.5, H)
    prior = rng.dirichlet(np.ones(H))
    code = -np.log(prior)
    failures = 0
    trials = 2000
    for _ in range(trials):
        emp = rng.binomial(n, risks) / n
        failures += any(occam_bound(e, n, cn, delta) < r for e, cn, r in zip(emp, code, risks))
    assert failures / trials <= delta


@pytest.mark.parametrize("u", [1, 2, 3])
def test_sidak_bound_upper_bounds_the_exact_cell_mass(u):
    """The shift-Sidak bound is valid in every regime, including priors narrower than the cell."""
    rng = np.random.default_rng(100 + u)
    for _ in range(40):
        code = PreferenceCode(random_psd(u, rng, rank=max(1, u - 1)))
        eps, lam = 10 ** rng.uniform(-2, 2), 10 ** rng.uniform(-1, 3)
        c = 10 ** rng.uniform(-1.5, 0.5, u)
        q = rng.integers(-3, 4, u)
        w = c * q
        try:
            exact = exact_cell_neglog_mass(q, c, eps * np.eye(u) + lam * code.F)
        except ValueError:  # cell mass underflows to 0: nothing to compare against
            continue
        checked = locals().get("checked", 0) + 1
        assert code.sidak_bound(w, c, eps, lam) >= exact - 1e-6
        assert code.code_bound(w, c, eps, lam) >= exact - 1e-6
    assert checked >= 20


def test_sidak_fixes_the_narrow_prior_regime():
    """When the prior is much narrower than the cell, Lemma 2 charges c^2 tr(Omega)/24 while the
    exact cost of the centre cell is ~0; the shift-Sidak bound tracks the exact value."""
    code = PreferenceCode(np.diag([1000.0, 0.01]))
    c, eps, lam = 0.5, 1.0, 10.0  # c^2 (eps + lam phi_1) = 2500 >> 1 along the first axis
    q = np.array([0, 1])
    exact = exact_cell_neglog_mass(q, c, eps * np.eye(2) + lam * code.F)
    l2, sd = code.lemma2_bound(c * q, c, eps, lam), code.sidak_bound(c * q, c, eps, lam)
    assert sd < l2 - 100 and sd - exact < 1.0
    assert code.code_bound(c * q, c, eps, lam) == min(l2, sd)
    # in the wide-prior regime the two bounds agree closely
    code2 = PreferenceCode(np.diag([0.1, 0.1]))
    q2, c2 = np.array([3, -2]), 0.01
    assert abs(code2.lemma2_bound(c2 * q2, c2, 1.0, 0.0) - code2.sidak_bound(c2 * q2, c2, 1.0, 0.0)) < 1e-3
