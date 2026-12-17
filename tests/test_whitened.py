"""Whitened coding: geometry, exact code, and white_certify.py end to end on the tiny judge."""

import math
import sys

import numpy as np
import pytest
from scipy.stats import norm

from test_trajectory import traj  # noqa: F401  (fixture)
from preference.whitened import (EPS_GRID, PI0_GRID, code_length, log_cell_mass, q_code,
                                 white_quantise, whiten_frame)


def spd(u, seed=0, decay=0.5):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((u, u)))
    return (Q * np.exp(-decay * np.arange(u))) @ Q.T


def test_whitened_length_is_the_fisher_quadratic():
    F = spd(12)
    w = np.random.default_rng(1).standard_normal(12)
    Vk, root = whiten_frame(F, 12)
    q, y, _ = white_quantise(w, Vk, root, 1e-9)
    assert 0.5 * np.sum(y ** 2) == pytest.approx(0.5 * w @ F @ w, rel=1e-9)
    # fine resolution reproduces w; the quadratic of w_hat matches the kept whitened length
    q, y, w_hat = white_quantise(w, Vk, root, 1e-6)
    assert np.allclose(w_hat, w, atol=1e-3)
    s = 0.05
    q, y, w_hat = white_quantise(w, Vk, root, s)
    assert 0.5 * w_hat @ F @ w_hat == pytest.approx(0.5 * np.sum((s * q) ** 2), rel=1e-9)


def test_coarse_resolution_zeroes_weak_directions():
    F = spd(20, decay=1.0)
    w = np.random.default_rng(2).standard_normal(20)
    Vk, root = whiten_frame(F, 20)
    q, y, _ = white_quantise(w, Vk, root, 0.5)
    assert (q[np.abs(y) < 0.25] == 0).all() and (q[np.abs(y) > 0.75] != 0).all()


def test_cell_masses_are_exact_and_sum_to_one():
    s, eps = 0.3, 2.0
    q = np.arange(-60, 61)
    m = np.exp(log_cell_mass(q, s, eps))
    sd = 1 / math.sqrt(eps)
    lo, hi = s * (q - 0.5), s * (q + 0.5)
    ref = np.where(lo > 0, norm.sf(lo, scale=sd) - norm.sf(hi, scale=sd),
                   norm.cdf(hi, scale=sd) - norm.cdf(lo, scale=sd))
    assert np.allclose(m, ref, rtol=1e-8, atol=1e-300)
    assert np.allclose(m, m[::-1], rtol=1e-12)  # symmetric about 0
    assert m.sum() == pytest.approx(1.0, abs=1e-12)
    # far tails stay finite (no log of 0)
    assert np.isfinite(log_cell_mass(np.array([10 ** 6, -10 ** 6]), s, eps)).all()


def test_spike_and_slab_prior_is_a_valid_code():
    # sum over a 1-D coordinate of exp(-code) <= 1 at a fixed grid point: check via the mixture
    s = 0.2
    for eps in (EPS_GRID[0], 1.0, EPS_GRID[-1]):
        lg = log_cell_mass(np.arange(-3000, 3001), s, eps)
        for pi0 in PI0_GRID:
            p = (1 - pi0) * np.exp(lg)
            p[3000] += pi0
            assert p.sum() <= 1 + 1e-9


def test_code_prefers_sparse_and_coarse():
    q_sparse = np.zeros(200, int); q_sparse[:5] = [3, -2, 1, 1, -1]
    q_dense = np.random.default_rng(0).integers(-3, 4, 200)
    assert q_code(q_sparse, 0.1)["nats"] < q_code(q_dense, 0.1)["nats"]
    assert q_code(np.zeros(500, int), 0.1)["nats"] < 15  # pi_ref is nearly free
    c = code_length(q_sparse, 0.1, 50, seed=1)
    assert c["total"] == pytest.approx(c["nats"] + c["overhead"]) and c["overhead"] >= math.log(50)
    assert c["nonzero"] == 5


def test_white_certify_end_to_end(tmp_path, tok, monkeypatch, traj):
    import copy
    import json

    import torch
    from conftest import build
    from datasets import Dataset
    from test_trajectory import test_trajectory_end_to_end

    test_trajectory_end_to_end(tmp_path, tok, monkeypatch, traj)
    out = next((tmp_path / "exp").rglob("loraxs_r2_n_20_e4_s_1"))
    res = json.loads((out / "trajectory.json").read_text())
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))

    for m in ("project_certify", "white_certify"):
        sys.modules.pop(m, None)
    import project_certify as pc
    import white_certify as wc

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
    monkeypatch.setattr(sys, "argv", ["white_certify.py", "--traj_dir", str(out), "--epochs", "final",
                                      "--ks", "2,4,8", "--s_grid", "0.001,0.01,0.1",
                                      "--max_heldout", "30"])
    wc.main()

    p = json.loads((out / "whitened.json").read_text())
    ks = [k for k in (2, 4, 8) if k <= p["u"]]
    assert p["menu_size"] == len(ks) * 3
    rows = [r for r in p["rows"] if r["kind"] == "whitened"]
    assert len(rows) == p["menu_size"] * len(p["epochs"])
    for r in rows:
        assert 0 <= r["train_risk"] <= r["bound"] <= 1
        assert r["code"]["total"] >= math.log(p["menu_size"])
        assert r["half_y2_kept"] == pytest.approx(r["half_wFw"], rel=1e-6, abs=1e-12)
    # coarser resolution: never more non-zero coordinates at the same k
    for k in ks:
        nz = [r["code"]["nonzero"] for r in rows if r["k"] == k]
        assert nz == sorted(nz, reverse=True)


def test_v2_code_rank_prior_and_family():
    from preference.whitened import code_length_v2, q_code_v2
    # change concentrated in the top-ranked directions: the rank-ordered prior wins and is cheaper
    q = np.zeros(400, int); q[:20] = np.random.default_rng(0).integers(-6, 7, 20); q[q == 0] = 1
    v1, v2 = q_code(q, 0.05), q_code_v2(q, 0.05)
    assert v2["family"] == "rank" and v2["nats"] < v1["nats"]
    # the v2 mixture contains the v1 spike-and-slab family: never more than ln(grid ratio) worse
    q_tail = np.zeros(400, int); q_tail[-20:] = 1
    n1 = len(EPS_GRID) * len(PI0_GRID)
    from preference.whitened import BETA_GRID
    n2 = n1 + len(EPS_GRID) * len(BETA_GRID)
    assert q_code_v2(q_tail, 0.05)["nats"] <= q_code(q_tail, 0.05)["nats"] + math.log(n2 / n1) + 1e-9
    c = code_length_v2(q, 0.05, 99, seed=1)
    assert c["total"] == pytest.approx(c["nats"] + c["overhead"])


def test_rank_prior_is_a_valid_code():
    s, eps, beta = 0.2, 3.0, 2.0
    for i in (1, 5, 50):
        lg = log_cell_mass(np.arange(-20000, 20001), s, eps * i ** beta)
        assert np.exp(lg).sum() == pytest.approx(1.0, abs=1e-9)


def test_gamma_frames():
    F = spd(10, decay=1.0)
    V2, r2 = whiten_frame(F, 10, 0.5)
    V4, r4 = whiten_frame(F, 10, 0.25)
    assert np.allclose(V2, V4) and np.allclose(r4 ** 2, r2)


def test_fisher_subspace_training_callback(traj):
    import torch
    from conftest import build
    from preference.coords import adapter_units, dim, get_w, set_w
    tt = traj

    model = build(adapter_type="lora_xs", rank=2, weight_tying=False, dtype=torch.float32)
    units = adapter_units(model, False)
    u = dim(units)
    # as in main(): the top eigenvectors, taken from eigh's output in reverse order (a view with
    # negative strides, which torch.tensor cannot take without a copy)
    G = np.random.default_rng(0).standard_normal((u, u))
    _, V = np.linalg.eigh(G @ G.T)
    B = V[:, ::-1][:, :3]
    assert B.strides[1] < 0
    cb = tt.ProjectW(B, False)
    set_w(units, torch.tensor(np.random.default_rng(1).standard_normal(u) * 0.01))
    cb.on_train_begin(None, None, None, model=model)
    w = get_w(units).numpy()
    assert np.allclose(B @ (B.T @ w), w, atol=1e-6)
    set_w(units, torch.tensor(w + 0.01 * np.random.default_rng(2).standard_normal(u)))
    cb.on_step_end(None, None, None, model=model)
    w = get_w(units).numpy()
    assert np.allclose(B @ (B.T @ w), w, atol=1e-6) and np.abs(w).max() > 0


def test_select_certify_matches_full_menu(tmp_path, tok, monkeypatch, traj):
    """Predicted selection: valid certificate, same menu (K) as white_certify --v2, and with every
    entry evaluated exactly it finds the same best bound as the full search."""
    import copy
    import json

    import torch
    from conftest import build
    from datasets import Dataset
    from test_trajectory import test_trajectory_end_to_end

    test_trajectory_end_to_end(tmp_path, tok, monkeypatch, traj)
    out = next((tmp_path / "exp").rglob("loraxs_r2_n_20_e4_s_1"))
    res = json.loads((out / "trajectory.json").read_text())
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))

    for m in ("project_certify", "white_certify", "select_certify"):
        sys.modules.pop(m, None)
    import project_certify as pc
    import select_certify as sc
    import white_certify as wc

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
    grid = ["--gammas", "0.5,0.25", "--s_grid", "0.001,0.01,0.1"]
    monkeypatch.setattr(sys, "argv", ["white_certify.py", "--traj_dir", str(out), "--epochs", "final",
                                      "--v2", "--max_heldout", "30", *grid])
    wc.main()
    full = json.loads((out / "whitened_v2.json").read_text())
    full_rows = [r for r in full["rows"] if r["kind"] == "whitened"]

    for top in (1, 6):
        monkeypatch.setattr(sys, "argv", ["select_certify.py", "--traj_dir", str(out),
                                          "--max_heldout", "30", "--exact_top", str(top), *grid])
        sc.main()
        p = json.loads((out / "select.json").read_text())
        assert p["menu_size"] == full["menu_size"] == 6
        assert len(p["rows"]) == 6 and len(p["chosen"]) == top
        assert (out / "grads_S.npz").exists()
        c = p["certificate"]
        assert 0 <= c["train_risk"] <= c["bound"] <= 1
        assert c["code"]["total"] >= math.log(6)
        # same codes as the full search, entry by entry
        for r in p["rows"]:
            f = [x for x in full_rows if x["gamma"] == r["gamma"] and x["s"] == r["s"]][0]
            assert r["code"]["total"] == pytest.approx(f["code"]["total"])
        if top == 6:  # every entry exact: the full search's best
            assert c["bound"] == pytest.approx(min(r["bound"] for r in full_rows), abs=1e-9)


def test_preserve_certify_joint_bound(tmp_path, tok, monkeypatch, traj):
    """Joint certificate: B (PAC-Bayes, delta/2) and D (disagreement on fresh prompts, delta/2);
    fresh prompts are outside S and outside the reporting held-out set."""
    import copy
    import json

    import torch
    from conftest import build
    from datasets import Dataset
    from test_trajectory import test_trajectory_end_to_end

    test_trajectory_end_to_end(tmp_path, tok, monkeypatch, traj)
    out = next((tmp_path / "exp").rglob("loraxs_r2_n_20_e4_s_1"))
    res = json.loads((out / "trajectory.json").read_text())
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))

    for m in ("project_certify", "select_certify", "preserve_certify"):
        sys.modules.pop(m, None)
    import preserve_certify as pv
    import project_certify as pc
    import select_certify as sc

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    base = build(adapter_type="lora_xs", rank=2, weight_tying=False, dtype=torch.float32)
    monkeypatch.setattr(pc, "build_adapter", lambda *a, **k: copy.deepcopy(base))
    pool = Dataset.from_dict({"i": list(range(60))})
    monkeypatch.setattr(pc, "load_splits", lambda name: (pool, None))
    seen = []

    def prompts(ds, m, d):
        seen.append(list(ds["i"]))
        return [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]

    monkeypatch.setattr(pc, "judge_prompts", prompts)
    monkeypatch.setattr(pc, "load_calibration",
                        lambda name, n, seed: Dataset.from_dict({"i": list(range(200, 212))}))
    monkeypatch.setattr(pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(pc, "MAX_MODEL_LEN", {aegis: 64})
    grid = ["--gammas", "0.5,0.25", "--s_grid", "0.001,0.01,0.1"]
    monkeypatch.setattr(sys, "argv", ["select_certify.py", "--traj_dir", str(out),
                                      "--max_heldout", "30", *grid])
    sc.main()
    seen.clear()
    monkeypatch.setattr(sys, "argv", ["preserve_certify.py", "--traj_dir", str(out), "--taus",
                                      "none,0.05", "--m", "100", "--ms_report", "5",
                                      "--max_heldout", "30"])
    pv.main()

    # joint-optimised pick: needs predicted calibration flips; writes its own files
    monkeypatch.setattr(sys, "argv", ["select_certify.py", "--traj_dir", str(out), "--max_heldout",
                                      "30", "--flip_prompts", "cal", "--out_name", "select_flips.json",
                                      *grid])
    sc.main()
    fl = json.loads((out / "select_flips.json").read_text())
    assert all(0 <= r["pred_flip_cal"] <= 1 and 0 <= r["pred_flip_S"] <= 1 for r in fl["rows"])
    fine = min(fl["rows"], key=lambda r: r["s"])
    assert fine["pred_flip_cal"] <= max(r["pred_flip_cal"] for r in fl["rows"])
    monkeypatch.setattr(sys, "argv", ["preserve_certify.py", "--traj_dir", str(out), "--taus",
                                      "joint", "--m", "100", "--ms_report", "5", "--max_heldout",
                                      "30", "--select_name", "select_flips.json", "--out_name",
                                      "preserve_joint.json"])
    pv.main()
    pj = json.loads((out / "preserve_joint.json").read_text())
    assert pj["results"][0]["tau"] == "joint" and pj["results"][0]["pred_flip_cal"] is not None
    seen.clear()
    monkeypatch.setattr(sys, "argv", ["preserve_certify.py", "--traj_dir", str(out), "--taus",
                                      "none,0.05", "--m", "100", "--ms_report", "5",
                                      "--max_heldout", "30"])
    pv.main()

    p = json.loads((out / "preserve.json").read_text())
    s_idx = set(pc.subsample_indices(60, 20, res["config"]["subsample_seed"]))
    report = set(pc.reporting_heldout(res["config"], 60, 30))
    fresh = set(seen[0])
    assert p["m"] == len(fresh) == 10 and not fresh & s_idx and not fresh & report
    assert len(p["results"]) == 2
    for r in p["results"]:
        assert 0 <= r["train_risk"] <= r["B"] <= 1
        for v in r["D"].values():
            assert v["disagreement"] <= v["D"] <= 1
        assert r["B_plus_D"] == pytest.approx(r["B"] + r["D"]["10"]["D"])
    # delta is split: B uses delta/2, so it is at least the delta-bound
    from preference.occam import occam_bound
    r = p["results"][0]
    assert r["B"] >= occam_bound(r["train_risk"], p["n"], r["code"], 0.05) - 1e-12


def test_step_profile_and_flip_sensitivity():
    from preference.whitened import (code_length_v2, flip_sensitivity, step_profile, white_quantise,
                                     whiten_frame)

    rng = np.random.default_rng(0)
    G = rng.standard_normal((50, 6)) * np.array([3, 2, 1, 0.5, 0.2, 0.0])
    l0 = rng.standard_normal(50)
    F = (G.T @ G) / 50
    Vk, root = whiten_frame(F, 6, 0.5)
    sig = flip_sensitivity(Vk, G, l0)
    assert sig.shape == (6,) and np.all(sig >= 0) and sig[0] > sig[3]
    assert step_profile(0.1, sig, root, 0.0) == 0.1                     # kappa = 0: common step
    st = step_profile(0.1, sig, root, 1.0)
    ok = root > 0
    assert np.isclose(np.exp(np.mean(np.log(st[ok]))), 0.1)           # geometric mean stays s
    assert st[0] < st[3]                                                # sensitive: finer
    q, _, w_hat = white_quantise(rng.standard_normal(6), Vk, root, st)  # vector steps round-trip
    assert np.all(np.isfinite(w_hat))
    c = code_length_v2(q, st, 3, 1)
    assert np.isfinite(c["total"]) and c["total"] > 0


def test_select_and_preserve_with_kappas(tmp_path, tok, monkeypatch, traj):
    import copy
    import json

    import torch
    from conftest import build
    from datasets import Dataset
    from test_trajectory import test_trajectory_end_to_end

    test_trajectory_end_to_end(tmp_path, tok, monkeypatch, traj)
    out = next((tmp_path / "exp").rglob("loraxs_r2_n_20_e4_s_1"))
    res = json.loads((out / "trajectory.json").read_text())
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))
    if "G" not in np.load(res["fisher_dir"] + "/fisher.npz").files:
        pytest.skip("fixture Fisher has no calibration gradients")

    for m in ("project_certify", "select_certify", "preserve_certify"):
        sys.modules.pop(m, None)
    import preserve_certify as pv
    import project_certify as pc
    import select_certify as sc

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
    monkeypatch.setattr(sys, "argv", ["select_certify.py", "--traj_dir", str(out), "--max_heldout", "30",
                                      "--gammas", "0.5", "--s_grid", "0.01,0.1", "--kappas", "0,1",
                                      "--flip_prompts", "cal", "--out_name", "sk.json"])
    sc.main()
    p = json.loads((out / "sk.json").read_text())
    assert p["menu_size"] == 4 and {r["kappa"] for r in p["rows"]} == {0.0, 1.0}
    k0 = [r for r in p["rows"] if r["kappa"] == 0.0]
    k1 = [r for r in p["rows"] if r["kappa"] == 1.0]
    assert any(a["code"]["total"] != b["code"]["total"] for a, b in zip(k0, k1))
    monkeypatch.setattr(sys, "argv", ["preserve_certify.py", "--traj_dir", str(out), "--taus", "joint",
                                      "--m", "100", "--ms_report", "5", "--max_heldout", "30",
                                      "--select_name", "sk.json", "--out_name", "pk.json",
                                      "--label_budgets", "all,2"])
    pv.main()
    r = json.loads((out / "pk.json").read_text())["results"][0]
    assert r["kappa"] in (0.0, 1.0) and 0 <= r["train_risk"] <= r["B"] <= 1
    lab = r["labelled"]
    assert lab["all"]["labels"] == lab["all"]["disagreements"] and lab["2"]["labels"] <= 2
    assert lab["all"]["B_plus_gap"] == pytest.approx(r["B"] + lab["all"]["trained_minus_rounded"])


def test_labelled_gap_covers_the_true_gap():
    """Coverage check: the bound on R(w) - R(w_hat) and on R(w_hat) - R(w) holds in >= 1 - delta of
    simulated draws, for all labels and for a random subset of the disagreements."""
    sys.modules.pop("preserve_certify", None)
    import preserve_certify as pv

    rng = np.random.default_rng(0)
    p, q, m, delta = 0.05, 0.55, 2000, 0.1
    true_gap = p * (2 * q - 1)
    miss = {"all": [0, 0], 30: [0, 0]}
    for _ in range(400):
        dis = rng.random(m) < p
        w_wrong = np.zeros(m, bool)
        w_wrong[dis] = rng.random(dis.sum()) < q
        for b in miss:
            g = pv.labelled_gap(dis, w_wrong, b, rng, delta)
            miss[b][0] += g["trained_minus_rounded"] < true_gap
            miss[b][1] += g["rounded_minus_trained"] < -true_gap
            if b == 30:
                assert g["labels"] == min(30, int(dis.sum()))
    for b, (a, c) in miss.items():
        assert a / 400 <= delta and c / 400 <= delta, (b, a, c)
    g = pv.labelled_gap(np.zeros(10, bool), np.zeros(10, bool), "all", rng, delta)
    assert g["labels"] == 0 and g["trained_minus_rounded"] >= 0   # no disagreement: tiny bound
