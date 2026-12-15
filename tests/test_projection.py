"""Projection certificates: frames, quantisation, codes, the menu, and project_certify.py end to end."""

import math
import sys

import numpy as np
import pytest
import torch
from conftest import build

from test_trajectory import traj  # noqa: F401  (fixture)
from preference.projection import (KINDS, code_lengths, default_ks, fisher_eig, frame, menu,
                                   project_quantise)


def spd(u, seed=0, decay=1.0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((u, u)))
    phi = np.exp(-decay * np.arange(u))
    return (Q * phi) @ Q.T, phi, Q


@pytest.mark.parametrize("kind", KINDS)
def test_frames_are_orthonormal(kind):
    F, *_ = spd(12)
    phi, V = fisher_eig(F)
    for k in (1, 5, 12):
        B, g = frame(kind, k, phi, V, seed=3)
        assert B.shape == (12, k) and g.shape == (k,)
        assert np.allclose(B.T @ B, np.eye(k), atol=1e-10)
        assert (g > 0).all()


def test_fisher_frame_is_top_k_and_steps_follow_eigenvalues():
    F, phi_true, _ = spd(10, decay=0.7)
    phi, V = fisher_eig(F)
    assert np.allclose(phi, phi_true, rtol=1e-8)
    B, g = frame("fisher_scaled", 4, phi, V)
    assert np.allclose(np.diag(B.T @ F @ B), phi[:4])
    # equal behavioural cost per step: phi_i g_i^2 constant
    assert np.allclose(phi[:4] * g ** 2, phi[0])
    _, g1 = frame("fisher_uniform", 4, phi, V)
    assert np.allclose(g1, 1)
    _, gs = frame("fisher_sqrt", 4, phi, V)
    assert np.allclose(gs ** 2, g) and (gs >= 1).all()


def test_random_frames_depend_only_on_seed():
    F, *_ = spd(8)
    phi, V = fisher_eig(F)
    a, _ = frame("random_uniform", 3, phi, V, seed=1)
    b, _ = frame("random_uniform", 3, phi, V, seed=1)
    c, _ = frame("random_uniform", 3, phi, V, seed=2)
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_projection_of_a_vector_in_the_subspace_is_lossless_up_to_quantisation():
    F, *_ = spd(16)
    phi, V = fisher_eig(F)
    B, g = frame("fisher_uniform", 5, phi, V)
    w = B @ np.array([0.3, -0.2, 0.1, 0.05, -0.4])
    q, c, s, w_hat = project_quantise(w, B, g, bits=8)
    assert np.allclose(s, c)
    assert np.linalg.norm(w - w_hat) <= 0.5 * c * math.sqrt(5) + 1e-12
    # full rotation, uniform steps: same error as quantising the rotated coordinates
    Bu, gu = frame("fisher_uniform", 16, phi, V)
    q2, c2, _, w2 = project_quantise(w, Bu, gu, bits=8)
    assert np.allclose(Bu @ (c2 * q2), w2)


def test_codes_grow_with_k_and_bits_and_pay_for_the_menu():
    F, *_ = spd(32, decay=0.3)
    phi, V = fisher_eig(F)
    w = np.random.default_rng(0).standard_normal(32) * 0.1
    lens = {}
    for k in (4, 16, 32):
        B, g = frame("fisher_scaled", k, phi, V)
        q, c, s, _ = project_quantise(w, B, g, 4)
        lens[k] = code_lengths(q, s, B.T @ F @ B, 4, 10, seed=1)
        assert lens[k]["uniform"] == pytest.approx(lens[k]["overhead"] + k * 4 * math.log(2))
        assert lens[k]["overhead"] >= math.log(10)
    assert lens[4]["iso"] < lens[16]["iso"] < lens[32]["iso"]
    assert lens[4]["uniform"] < lens[32]["uniform"]
    # a bigger menu costs exactly its log
    B, g = frame("fisher_scaled", 4, phi, V)
    q, c, s, _ = project_quantise(w, B, g, 4)
    a = code_lengths(q, s, B.T @ F @ B, 4, 10, seed=1)
    b = code_lengths(q, s, B.T @ F @ B, 4, 1000, seed=1)
    assert b["iso"] - a["iso"] == pytest.approx(math.log(100))


def test_zero_projection_is_cheap():
    F, *_ = spd(16)
    phi, V = fisher_eig(F)
    B, g = frame("fisher_scaled", 8, phi, V)
    q, c, s, w_hat = project_quantise(np.zeros(16), B, g, 4)
    assert not q.any() and not w_hat.any()
    codes = code_lengths(q, s, B.T @ F @ B, 4, 1, seed=1)
    assert codes["iso"] < codes["uniform"] and codes["iso"] < 20


def test_menu_counts_every_configuration():
    items = menu(64, [4, 16, 64, 128], list(KINDS), [3, 4], [0, 1])
    # k = 128 > u dropped; per (bits, k): 3 Fisher kinds + 2 random seeds
    assert len(items) == 2 * 3 * 5
    assert default_ks(64) == [4, 8, 16, 32, 64] and default_ks(10) == [4, 8, 10]


def test_project_certify_end_to_end(tmp_path, tok, monkeypatch, traj):
    """Runs on the trajectory written by the trajectory test, with the tiny judge."""
    import copy
    import json

    from datasets import Dataset
    from test_trajectory import test_trajectory_end_to_end

    test_trajectory_end_to_end(tmp_path, tok, monkeypatch, traj)
    out = next((tmp_path / "exp").rglob("loraxs_r2_n_20_e4_s_1"))
    res = json.loads((out / "trajectory.json").read_text())
    # the trajectory test's configuration lacks a couple of keys a real run has
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))

    sys.modules.pop("project_certify", None)
    import project_certify as pc

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    base = build(adapter_type="lora_xs", rank=2, weight_tying=False, dtype=torch.float32)
    monkeypatch.setattr(pc, "build_adapter", lambda *a, **k: copy.deepcopy(base))
    pool = Dataset.from_dict({"i": list(range(60))})
    monkeypatch.setattr(pc, "load_splits", lambda name: (pool, None))
    monkeypatch.setattr(pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(pc, "load_calibration",
                        lambda name, n, seed: Dataset.from_dict({"i": list(range(200, 212))}))
    monkeypatch.setattr(pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(pc, "MAX_MODEL_LEN", {aegis: 64})
    monkeypatch.setattr(sys, "argv", ["project_certify.py", "--traj_dir", str(out),
                                      "--epochs", "best,final", "--ks", "2,4,8", "--bits", "4",
                                      "--random_seeds", "0,1", "--max_heldout", "30"])
    pc.main()

    p = json.loads((out / "projection.json").read_text())
    u = p["u"]
    ks = [k for k in (2, 4, 8) if k <= u]
    assert p["menu_size"] == len(ks) * 5
    assert p["n"] == 20 and p["n_heldout"] == 30
    per_epoch = 1 + p["menu_size"]  # the unprojected 'full' row + every menu item
    assert len(p["rows"]) == per_epoch * len(p["epochs"])
    for r in p["rows"]:
        assert 0 <= r["train_risk"] <= 1 and 0 <= r["heldout_risk"] <= 1
        assert r["kl_true"] >= -1e-9
        for name, b in r["bounds"].items():
            assert r["train_risk"] <= b <= 1, (name, r)
        if r["kind"] != "full":
            assert r["codes"]["iso"] >= math.log(p["menu_size"])
            assert 0 <= r["norm2_kept"] <= 1 + 1e-9
    # a full-rank Fisher frame keeps all of w; the code charges more for more directions
    full_frame = [r for r in p["rows"] if r["kind"] == "fisher_uniform" and r["k"] == u]
    assert all(abs(r["norm2_kept"] - 1) < 1e-9 for r in full_frame)
