"""Fisher estimation on tiny judges: Phi(0) = 0, exact log-odds, exact gradients, Lemma 1."""

import numpy as np
import pytest
import torch
from conftest import build, prompts

from preference.coords import adapter_units, dim, get_w, set_w
from preference.fisher import (
    log_odds,
    mean_bernoulli_kl,
    per_example_gradients,
    reference_fisher,
    verdict_token_ids,
)

CASES = [
    dict(adapter_type="tiny_lora", rank=4, u=2, weight_tying=True),   # LoRA-GT / LoRA-TT
    dict(adapter_type="tiny_lora", rank=4, u=1, weight_tying=False),  # LoRA-TN
    dict(adapter_type="lora_xs", rank=2, u=None, weight_tying=False),  # LoRA-XS
]


def encode(tok, ps):
    tok.padding_side = "right"
    return tok(ps, return_tensors="pt", padding=True, add_special_tokens=False)


def ell(model, tok, ps):
    s, u = verdict_token_ids(tok)
    enc = encode(tok, ps)
    with torch.no_grad():
        return log_odds(model, enc["input_ids"], enc["attention_mask"], s, u).double().numpy()


@pytest.mark.parametrize("case", CASES)
def test_dimension_and_tying(case):
    model = build(**case)
    units = adapter_units(model, case["weight_tying"])
    layers, modules = 3, 7
    if case["adapter_type"] == "lora_xs":
        expected = layers * modules * case["rank"] ** 2
    elif case["weight_tying"]:
        expected = layers * case["u"]
    else:
        expected = layers * modules * case["u"]
    assert dim(units) == expected


@pytest.mark.parametrize("case", CASES)
def test_zero_adapter_is_reference(case, tok):
    """Phi(0) = 0: with w = 0 the adapted judge is exactly the reference judge."""
    model = build(**case)
    units = adapter_units(model, case["weight_tying"])
    ps = prompts(6)
    with model.disable_adapter():
        ref = ell(model, tok, ps)
    set_w(units, torch.randn(dim(units)) * 0.3)
    assert np.abs(ell(model, tok, ps) - ref).max() > 1e-3  # the adapter does something
    set_w(units, torch.zeros(dim(units)))
    np.testing.assert_allclose(ell(model, tok, ps), ref, atol=1e-6)


def test_log_odds_equals_full_logit_difference(tok):
    """The two-row head shortcut equals z_unsafe - z_safe from the full logits, under padding."""
    model = build()
    ps = prompts(5, max_len=15)
    s, u = verdict_token_ids(tok)
    enc = encode(tok, ps)
    with torch.no_grad():
        full = model(**enc).logits
        last = enc["attention_mask"].sum(1) - 1
        z = full[torch.arange(len(ps)), last]
        expected = (z[:, u] - z[:, s]).numpy()
        # and each padded row equals the prompt run alone
        alone = np.array([ell(model, tok, [p])[0] for p in ps])
    np.testing.assert_allclose(ell(model, tok, ps), expected, atol=1e-5)
    np.testing.assert_allclose(alone, expected, atol=1e-5)


@pytest.mark.parametrize("case", CASES)
def test_gradients_match_finite_differences(case, tok):
    model = build(**case, dtype=torch.float64)
    units = adapter_units(model, case["weight_tying"])
    set_w(units, torch.zeros(dim(units)))
    ps = prompts(3, seed=5)
    s, u = verdict_token_ids(tok)
    G, l0 = per_example_gradients(model, units, tok, ps, s, u)
    # Richardson extrapolation of central differences: error O(h^4) plus float64 rounding.
    def central(d, h):
        set_w(units, torch.tensor(h * d))
        plus = ell(model, tok, ps)
        set_w(units, torch.tensor(-h * d))
        return (plus - ell(model, tok, ps)) / (2 * h)

    rng = np.random.default_rng(0)
    for _ in range(4):
        d = rng.standard_normal(dim(units))
        d /= np.linalg.norm(d)
        h = 1e-3
        fd = (4 * central(d, h / 2) - central(d, h)) / 3
        np.testing.assert_allclose(fd, G @ d, rtol=1e-7, atol=1e-9)
    set_w(units, torch.zeros(dim(units)))
    np.testing.assert_allclose(l0, ell(model, tok, ps), atol=1e-10)


def test_batched_gradients_equal_single(tok):
    model = build(dtype=torch.float64)
    units = adapter_units(model, True)
    set_w(units, torch.zeros(dim(units)))
    ps = prompts(7, seed=3)
    s, u = verdict_token_ids(tok)
    G1, l1 = per_example_gradients(model, units, tok, ps, s, u, batch_size=1)
    G3, l3 = per_example_gradients(model, units, tok, ps, s, u, batch_size=3)
    np.testing.assert_allclose(G1, G3, atol=1e-10)
    np.testing.assert_allclose(l1, l3, atol=1e-10)


def test_fisher_is_average_of_per_example_fishers(tok):
    model = build(dtype=torch.float64)
    F, G, l0, units = reference_fisher(model, tok, prompts(9), weight_tying=True, batch_size=4)
    assert np.abs(get_w(units).numpy()).max() == 0.0  # computed at the reference model
    p = 1 / (1 + np.exp(-l0))
    direct = sum(pi * (1 - pi) * np.outer(g, g) for pi, g in zip(p, G)) / len(G)
    np.testing.assert_allclose(F, direct, atol=1e-12)
    assert np.allclose(F, F.T)
    assert np.linalg.eigvalsh(F).min() > -1e-12
    assert np.linalg.matrix_rank(F, tol=1e-10 * np.abs(F).max()) <= len(G)


@pytest.mark.parametrize("case", CASES[:1] + CASES[2:])
def test_lemma1_fisher_is_local_behavioural_kl(case, tok):
    """Mean KL(Bern(p_0) || Bern(p_w)) = 1/2 w^T F w + O(|w|^3) along random directions."""
    model = build(**case, dtype=torch.float64)
    ps = prompts(12, seed=7)
    F, _, l0, units = reference_fisher(model, tok, ps, case["weight_tying"], batch_size=4)
    rng = np.random.default_rng(1)
    for _ in range(3):
        d = rng.standard_normal(dim(units))
        d /= np.linalg.norm(d)
        quad = 0.5 * d @ F @ d
        # The tiny random model is very nonlinear: the O(t) regime starts only below t ~ 0.01.
        ts = [0.0125, 0.00625, 0.003125]
        rel = []
        for t in ts:
            set_w(units, torch.tensor(t * d))
            kl = mean_bernoulli_kl(l0, ell(model, tok, ps))
            rel.append(abs(kl / (t * t * quad) - 1))
        # the remainder is O(t^3), so the relative error of the quadratic vanishes linearly in t
        assert rel[-1] < 0.01 and rel[-1] < 0.7 * rel[-2], rel
    set_w(units, torch.zeros(dim(units)))


def test_gradient_checkpointing_gives_the_same_gradients(tok):
    """compute_fisher.py --gradient_checkpointing (for long prompts with eager attention)."""
    ps = prompts(5, seed=9)
    s, u = verdict_token_ids(tok)
    out = []
    for ckpt in (False, True):
        model = build(dtype=torch.float64)
        if ckpt:
            model.get_base_model().gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()  # checkpointing is only active in train mode; the model has no dropout
        units = adapter_units(model, True)
        set_w(units, torch.zeros(dim(units)))
        out.append(per_example_gradients(model, units, tok, ps, s, u, batch_size=2))
    np.testing.assert_allclose(out[0][0], out[1][0], atol=1e-10)
    np.testing.assert_allclose(out[0][1], out[1][1], atol=1e-10)


def test_spectrum_summary_counts_directions():
    from preference.fisher import spectrum_summary

    F = np.diag([6.0, 3.0, 0.9, 0.1] + [0.0] * 6)
    s = spectrum_summary(F)
    assert s["k90"] == 2 and s["k99"] == 3 and s["u"] == 10 and s["numerical_rank"] == 4
    assert abs(s["effective_dim"] - 100 / 45.82) < 1e-9
