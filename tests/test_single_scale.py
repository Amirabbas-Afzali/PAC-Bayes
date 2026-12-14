"""The single-scale quantiser and the fixed-kappa divergence codes of the trajectory experiment."""

import math

import numpy as np
import pytest

from preference.code_length import exact_cell_neglog_mass
from preference.single_scale import EPS_GRID, certificates, quantise, to_bf16


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_quantise_is_on_the_grid_and_close(bits):
    rng = np.random.default_rng(bits)
    w = rng.standard_normal(500) * 0.03
    q, c = quantise(w, bits)
    assert c == to_bf16(c) and c > 0  # c is a bfloat16 value
    assert q.min() >= -(1 << (bits - 1)) and q.max() <= (1 << (bits - 1)) - 1
    err = np.abs(w - c * q)
    inside = np.abs(w) <= c * ((1 << (bits - 1)) - 0.5)
    assert np.all(err[inside] <= c / 2 + 1e-12)  # round to nearest inside the box
    if bits == 8:
        assert np.abs(w - c * q).max() < 0.01 * np.abs(w).max()


def test_quantise_zero_vector():
    q, c = quantise(np.zeros(7), 4)
    assert not q.any() and c > 0


def random_psd(u, rng, rank):
    A = rng.standard_normal((u, rank))
    return A @ A.T / rank


def test_certificates_are_upper_bounds_of_exact_codes():
    """The Gaussian code length used is >= -ln of the exact cell mass (Lemma 2), for every kappa."""
    rng = np.random.default_rng(0)
    F = random_psd(3, rng, 2)
    q, c = quantise(rng.standard_normal(3) * 0.2, 3)
    out = certificates(q, c, 3, F, 0.2, 1000, 0.05, seed=1)
    mean_eig = np.trace(F) / 3
    for kappa in (0, 1, 10, 100):
        v = out["codes"][f"gauss_k{kappa:g}"]
        Omega = v["eps"] * np.eye(3) + v["lam"] * F
        exact = exact_cell_neglog_mass(q, c, Omega)
        overhead = v["code_nats"] - (math.log(len(EPS_GRID)) + sum(v["terms"].values()))
        assert v["code_nats"] - overhead - math.log(len(EPS_GRID)) >= exact - 1e-6
        assert abs(v["lam"] - kappa * v["eps"] / mean_eig) < 1e-12


def test_divergence_code_charges_behavioural_movement():
    """Same |w|: an adapter along a high-Fisher direction costs more under kappa > 0, not under
    kappa = 0. This is the complexity-as-divergence the trajectory experiment reads."""
    F = np.diag([10.0, 0.01])
    c = 0.01
    along = np.array([20, 0])  # moves where the reference judge is sensitive
    across = np.array([0, 20])  # moves where it is not
    a = certificates(along, c, 8, F, 0.1, 1000, 0.05, seed=1)
    b = certificates(across, c, 8, F, 0.1, 1000, 0.05, seed=1)
    iso = "gauss_k0"
    assert abs(a["codes"][iso]["code_nats"] - b["codes"][iso]["code_nats"]) < 1e-9
    assert a["half_wFw"] > 100 * b["half_wFw"]
    for k in ("gauss_k10", "gauss_k100"):
        assert a["codes"][k]["code_nats"] > b["codes"][k]["code_nats"] + 1.0
        assert a["codes"][k]["bound"] >= b["codes"][k]["bound"]


def test_uniform_code_is_counting():
    q, c = quantise(np.random.default_rng(1).standard_normal(64), 4)
    out = certificates(q, c, 4, np.eye(64), 0.2, 500, 0.05, seed=1)
    overhead = out["codes"]["uniform"]["code_nats"] - 64 * 4 * math.log(2)
    assert abs(overhead - (math.log(0x7F7F) + math.log(2))) < 1e-9  # scale + Elias(seed = 1) = 1 bit
    for v in out["codes"].values():
        assert 0.2 <= v["bound"] <= 1
