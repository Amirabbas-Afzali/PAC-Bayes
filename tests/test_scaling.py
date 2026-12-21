"""Scaling the behavioural code: LoRA and VeRA frames (origin-relative coordinates), the damped
metric (dense and low-rank), projected gradients, and BeaverTails' calibration split."""

import copy
import json
import math
import sys

import numpy as np
import pytest
import torch
from conftest import build, prompts
from test_trajectory import run_trajectory, traj  # noqa: F401  (fixture)


@pytest.mark.parametrize("adapter_type,rank", [("lora", 1), ("vera", 8)])
def test_origin_is_pi_ref_and_round_trips(tok, adapter_type, rank):
    from preference.coords import adapter_units, dim, get_w, set_w
    from preference.diagnostics import log_odds_of

    model = build(adapter_type=adapter_type, rank=rank, weight_tying=False)
    units = adapter_units(model, False)
    u = dim(units)
    assert units.origin is not None and get_w(units).abs().max() == 0  # built adapter: w = 0
    ps = prompts(6)
    with torch.no_grad():
        l0 = log_odds_of(model, tok, ps, batch_size=3)
        with model.disable_adapter():
            l_base = log_odds_of(model, tok, ps, batch_size=3)
    assert np.allclose(l0, l_base, atol=1e-5)  # w = 0 is pi_ref
    w = torch.randn(u, dtype=torch.float64) * 0.1
    set_w(units, w)
    assert torch.allclose(get_w(units), w, atol=1e-6)
    with torch.no_grad():
        assert not np.allclose(log_odds_of(model, tok, ps, batch_size=3), l0, atol=1e-6)
    units2 = adapter_units(copy.deepcopy(model), False)  # origin survives a copy
    assert torch.equal(units2.origin, units.origin)
    assert torch.allclose(get_w(units2), w, atol=1e-6)


def test_fisher_is_rank_deficient_for_lora_and_vera(tok):
    """At pi_ref the gradient w.r.t. LoRA's A (B0 = 0) and VeRA's lambda_d (lambda_b = 0) vanishes:
    those directions can only be kept by damping."""
    from preference.fisher import reference_fisher

    for t, r, flat in (("lora", 1, "lora_A"), ("vera", 8, "vera_lambda_d")):
        model = build(adapter_type=t, rank=r, weight_tying=False)
        F, G, l0, units = reference_fisher(model, tok, prompts(10), False, batch_size=5)
        start, zero = 0, []
        for name, p in units:
            if flat in name:
                zero.append(np.abs(G[:, start:start + p.numel()]).max())
            start += p.numel()
        assert zero and max(zero) == 0


def _toy(N=30, u=80, seed=0):
    from preference.fisher import fisher_from_gradients

    rng = np.random.default_rng(seed)
    G = rng.standard_normal((N, u)) * np.linspace(3, 0.1, u)
    l0 = rng.standard_normal(N)
    return G, l0, fisher_from_gradients(G, l0), rng.standard_normal(u) * 0.3


def test_metric_undamped_is_the_old_code_and_low_rank_agrees():
    from preference.metric import Metric, code_length_damped
    from preference.whitened import code_length_v2, white_quantise, whiten_frame

    G, l0, F, w = _toy()
    dense, low = Metric.from_F(F), Metric.from_gradients(G, l0)
    assert not low.dense and len(low.phi) == 30 and low.trace == pytest.approx(dense.trace)
    for g in (0.5, 0.25):
        for s in (0.01, 0.1):
            Vk, root = whiten_frame(F, len(F), g)
            q, _, w_old = white_quantise(w, Vk, root, s)
            qd, rd, wd = dense.quantise(w, g, 0.0, s)
            assert rd is None and np.allclose(wd, w_old)
            assert code_length_damped(qd, rd, s, 99, 1)["total"] == pytest.approx(
                code_length_v2(q, s, 99, 1)["total"])
            ql, rl, wl = low.quantise(w, g, 0.0, s)
            assert rl is None and np.allclose(wl, w_old, atol=1e-5)  # same adapter, fewer zeros coded


def test_damping_keeps_flat_directions():
    from preference.metric import Metric, code_length_damped

    G, l0, F, w = _toy()
    for m in (Metric.from_F(F), Metric.from_gradients(G, l0)):
        errs = []
        for c in (0.0, 1e-2, 1e-1, 1.0):
            q, q_res, w_hat = m.quantise(w, 0.5, c, 0.01)
            errs.append(np.linalg.norm(w_hat - w))
            code = code_length_damped(q, q_res, 0.01, 99, 1)
            assert np.isfinite(code["total"]) and code["total"] > math.log(99)
            if not m.dense and c > 0:
                assert q_res is not None and len(q_res) == m.u
        assert errs[-1] < errs[0]  # damping recovers what the undamped code drops


def test_residual_prior_is_a_valid_code():
    """Each spike-and-slab component sums to 1 over the integers, so the mixture length is a code:
    for one coordinate, sum_q exp(-len(q)) <= 1."""
    from preference.metric import q_code_res

    for s in (0.05, 0.5):
        total = sum(math.exp(-q_code_res(np.array([q]), s)["nats"]) for q in range(-4000, 4001))
        assert total <= 1 + 1e-9
    # zeros are nearly free in a long all-zero block
    assert q_code_res(np.zeros(10 ** 6, np.int64), 0.1)["nats"] < 10


def test_projected_gradients_match_full(tok):
    from preference.coords import adapter_units, dim
    from preference.fisher import per_example_gradients, verdict_token_ids

    model = build(adapter_type="lora", rank=1, weight_tying=False)
    units = adapter_units(model, False)
    ps = prompts(7)
    G, l = per_example_gradients(model, units, tok, ps, *verdict_token_ids(tok), batch_size=3)
    M = np.random.default_rng(0).standard_normal((dim(units), 5))
    P, l2 = per_example_gradients(model, units, tok, ps, *verdict_token_ids(tok), batch_size=3,
                                  project=M)
    assert P.shape == (7, 5) and np.allclose(l, l2)
    assert np.allclose(P, G @ M, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("adapter_type,rank", [("lora", 1), ("vera", 8), ("lora_xs", 2)])
def test_large_frame_end_to_end(tmp_path, tok, monkeypatch, traj, adapter_type, rank):
    """trajectory -> select (damped menu, projected gradients) -> preserve, on the low-rank path
    (only calibration gradients stored), and checks the rebuilt frame's origin."""
    from datasets import Dataset

    seen = run_trajectory(tmp_path, tok, monkeypatch, traj, adapter_type=adapter_type, rank=rank,
                          dense_max=50)
    out, base = seen["out"], seen["base"]
    res = json.loads((out / "trajectory.json").read_text())
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))
    assert (res["config"]["origin_fp"] is None) == (adapter_type == "lora_xs")

    for m in ("project_certify", "select_certify", "preserve_certify"):
        sys.modules.pop(m, None)
    import preserve_certify as pv
    import project_certify as pc
    import select_certify as sc

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    monkeypatch.setattr(pc, "build_adapter", lambda *a, **k: copy.deepcopy(base))
    pool = Dataset.from_dict({"i": list(range(60))})
    monkeypatch.setattr(pc, "load_splits", lambda name: (pool, None))
    monkeypatch.setattr(pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(pc, "load_calibration",
                        lambda name, n, seed: Dataset.from_dict({"i": list(range(200, 212))}))
    monkeypatch.setattr(pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(pc, "MAX_MODEL_LEN", {aegis: 64})
    monkeypatch.setattr(sys, "argv", ["select_certify.py", "--traj_dir", str(out), "--max_heldout",
                                      "30", "--gammas", "0.5", "--s_grid", "0.00001,0.001,0.1"])
    sc.main()
    sel = json.loads((out / "select.json").read_text())
    assert sel["menu_size"] == 15 and not sel["metric"]["dense"]
    assert {r["damp"] for r in sel["rows"]} == {0.0, 1e-4, 1e-3, 1e-2, 1e-1}
    assert any(r["code"]["nonzero_res"] > 0 for r in sel["rows"])
    c = sel["certificate"]
    assert 0 <= c["train_risk"] <= c["bound"] <= 1 and c["code"]["total"] >= math.log(15)
    # the prediction is exact to first order: at the finest damped entry it is close to the truth
    monkeypatch.setattr(sys, "argv", ["preserve_certify.py", "--traj_dir", str(out), "--taus",
                                      "none,0.05", "--m", "100", "--ms_report", "5",
                                      "--max_heldout", "30"])
    pv.main()
    p = json.loads((out / "preserve.json").read_text())
    assert p["fisher_dir"] == sel["fisher_dir"] == res["fisher_dir"]
    for r in p["results"]:
        assert 0 <= r["train_risk"] <= r["B"] <= 1 and "damp" in r
        assert r["code"] == pytest.approx(
            [x for x in sel["rows"] if x["damp"] == r["damp"] and x["s"] == r["s"]][0]["code"]["total"])
    # certify with another Fisher of the same frame (other calibration prompts): accepted, recorded
    import shutil

    other_f = tmp_path / "fisher_other"
    shutil.copytree(res["fisher_dir"], other_f)
    monkeypatch.setattr(sys, "argv", ["select_certify.py", "--traj_dir", str(out), "--max_heldout",
                                      "30", "--gammas", "0.5", "--s_grid", "0.00001,0.001,0.1",
                                      "--fisher_dir", str(other_f), "--out_name", "select_x.json"])
    sc.main()
    assert json.loads((out / "select_x.json").read_text())["fisher_dir"] == str(other_f)
    meta = json.loads((other_f / "fisher_meta.json").read_text())
    meta["config"]["rank"] = rank + 1
    (other_f / "fisher_meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit):
        sc.main()
    # a frame rebuilt with another origin is refused
    other = build(adapter_type=adapter_type, rank=rank, weight_tying=False, seed=7)
    monkeypatch.setattr(pc, "build_adapter", lambda *a, **k: copy.deepcopy(other))
    if adapter_type == "lora":  # VeRA's origin (d_initial, 0) does not depend on the seed
        with pytest.raises(SystemExit):
            pv.main()


def test_beavertails_calibration_is_set_aside(monkeypatch):
    from datasets import Dataset

    import preference.calibration as cal
    import utils.data as data

    train = Dataset.from_dict({"k": list(range(5000))})
    test = Dataset.from_dict({"k": list(range(10))})
    monkeypatch.setattr(data, "load_dataset",
                        lambda name, split=None, **kw: train if split == "330k_train" else test)
    monkeypatch.setattr(data, "BEAVERTAILS_CAL", 300)
    pool, tst = data.load_splits(data.BEAVERTAILS)
    c = cal.load_calibration(data.BEAVERTAILS)
    assert len(pool) == 4700 and len(c) == 300 and len(tst) == 10
    assert not set(pool["k"]) & set(c["k"]) and set(pool["k"]) | set(c["k"]) == set(range(5000))
    assert c["k"] == cal.load_calibration(data.BEAVERTAILS)["k"]  # fixed
    assert len(cal.load_calibration(data.BEAVERTAILS, n=50)) == 50


@pytest.mark.parametrize("adapter_type,rank", [("lora", 1), ("vera", 8)])
def test_compute_fisher_main_large_frame(tmp_path, tok, monkeypatch, adapter_type, rank):
    """compute_fisher.py's main() for a frame above DENSE_MAX: no F, float32 G, spectrum from the
    Gram matrix, and the origin recorded for train_trajectory's check."""
    from conftest import tiny_llama

    import adapters.build as build_mod
    import compute_fisher
    from preference.coords import adapter_units, origin_fingerprint
    from preference.fisher import fisher_from_gradients, reference_fisher
    from preference.metric import Metric

    base = tiny_llama(0)
    monkeypatch.setattr(build_mod, "load_base_model", lambda name, device_map=None: copy.deepcopy(base))
    monkeypatch.setattr(compute_fisher, "load_calibration", lambda name, n, seed: list(range(24)))
    monkeypatch.setattr(compute_fisher, "judge_prompts",
                        lambda rows, m, d: (prompts(len(rows), seed=11), [True] * len(rows)))
    monkeypatch.setattr(compute_fisher, "load_tokenizer", lambda name, **kw: tok)
    monkeypatch.setattr(compute_fisher, "DENSE_MAX", 100)
    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    monkeypatch.setattr(sys, "argv", [
        "compute_fisher.py", "--base_model", "tiny-llama", "--dataset_name", aegis,
        "--adapter_type", adapter_type, "--rank", str(rank), "--seed", "1", "--batch_size", "4",
        "--add_special_tokens", "0", "--output_root", str(tmp_path / "exp")])
    compute_fisher.main()
    out = tmp_path / "exp" / aegis.split("/")[-1] / "tiny-llama" / "fisher" / f"{adapter_type}_r{rank}_s_1"
    data = np.load(out / "fisher.npz")
    meta = json.loads((out / "fisher_meta.json").read_text())
    assert "F" not in data.files and data["G"].dtype == np.float32 and data["G"].shape[0] == 24
    model = build(adapter_type=adapter_type, rank=rank, weight_tying=False)
    assert meta["config"]["origin_fp"] == pytest.approx(origin_fingerprint(adapter_units(model, False)))
    F, G, l0, _ = reference_fisher(model, tok, prompts(24, seed=11), False, batch_size=4)
    phi = np.linalg.eigvalsh(F)[::-1]
    assert meta["spectrum"]["trace"] == pytest.approx(phi.sum(), rel=1e-4)
    m = Metric.load(str(out))
    assert not m.dense and m.u == F.shape[0] and len(m.phi) <= 24
    np.testing.assert_allclose(m.phi, phi[:len(m.phi)], rtol=1e-3, atol=1e-6 * phi[0])


def test_token_budget_batches_give_the_same_gradients(tok):
    from preference.coords import adapter_units
    from preference.fisher import per_example_gradients, verdict_token_ids

    model = build(adapter_type="lora_xs", rank=2, weight_tying=False)
    units = adapter_units(model, False)
    ps = sorted(prompts(9), key=len)
    ps[-1] = ps[-1] + " w1" * 30  # one long prompt
    ids = verdict_token_ids(tok)
    G, l = per_example_gradients(model, units, tok, ps, *ids, batch_size=4)
    G2, l2 = per_example_gradients(model, units, tok, ps, *ids, batch_size=4, max_batch_tokens=40)
    assert np.allclose(l, l2, atol=1e-5) and np.allclose(G, G2, rtol=1e-4, atol=1e-6)


def test_calibration_capture_core():
    """capture(): exact against a direct projection; 1 once the calibration span is all of R^u."""
    import calibration_capture as cc

    rng = np.random.default_rng(0)
    u, R = 30, 120
    G = rng.standard_normal((R, u)) * np.linspace(2, 0.1, u)
    w = rng.standard_normal(u)
    l0 = rng.standard_normal(R)
    safe = rng.random(R) < 0.5
    cal, unseen, train = np.arange(0, 60), np.arange(60, 90), np.arange(90, 120)
    g16, sc = (G / np.abs(G).max(1, keepdims=True)).astype(np.float16), np.abs(G).max(1)
    M, A = cc.gram_and_moves(g16, sc, w[:, None], "cpu", col_chunk=7)
    rel = lambda x, y: np.linalg.norm(x - y) / np.linalg.norm(y)  # noqa: E731  (float16 storage)
    assert rel(M, G @ G.T) < 2e-3 and rel(A[:, 0], G @ w) < 2e-3
    out = cc.capture(G @ G.T, G @ w, l0, safe, cal, {"unseen": unseen, "train": train}, [10, 20, 60])
    for N in (10, 20):
        Q, _ = np.linalg.qr(G[cal[:N]].T)
        proj = G[unseen] @ (Q @ (Q.T @ w))
        want = 1 - ((G[unseen] @ w - proj) ** 2).sum() / ((G[unseen] @ w) ** 2).sum()
        assert out["unseen"][N]["capture"] == pytest.approx(want, abs=1e-8)
        assert out["unseen"][N]["rank"] == N
    assert out["train"][60]["capture"] == pytest.approx(1.0, abs=1e-8)  # N >= u: everything
    assert out["train"][60]["err_proj"] == out["train"][60]["err_w"]


def test_calibration_capture_main(tmp_path, tok, monkeypatch):
    """main() end to end on the tiny model (dataset, prompts and S mocked)."""
    from datasets import Dataset
    from conftest import tiny_llama

    import adapters.build as build_mod
    import calibration_capture as cc
    import select_certify as sc

    base = tiny_llama(0)
    monkeypatch.setattr(build_mod, "load_base_model", lambda name, device_map=None: copy.deepcopy(base))
    test = Dataset.from_dict({"i": list(range(400))})
    monkeypatch.setattr(cc, "load_dataset", lambda name, split=None: test)
    monkeypatch.setattr(cc.pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(7 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(cc.pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(cc.pc, "MAX_MODEL_LEN", {"PKU-Alignment/BeaverTails": 64})
    monkeypatch.setattr(sc, "training_set", lambda cfg: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in range(50)], np.array([bool(i % 3) for i in range(50)])))
    run = tmp_path / "run"
    run.mkdir()
    model = build(adapter_type="lora", rank=1, weight_tying=False)
    from preference.coords import adapter_units, dim

    u = dim(adapter_units(model, False))
    np.savez(run / "w.npz", w=np.random.default_rng(0).standard_normal((2, u)) * 0.01,
             epoch=np.array([-1.0, 6.0]))
    (run / "trajectory.json").write_text(json.dumps({"config": {
        "base_model": "tiny", "adapter_type": "lora", "rank": 1, "seed": 1}}))
    monkeypatch.setattr(sys, "argv", [
        "calibration_capture.py", "--base_model", "tiny", "--adapter_type", "lora", "--rank", "1",
        "--runs", str(run), "--Ns", "20,100,300", "--n_unseen", "60", "--max_train", "40",
        "--chunk", "64", "--output_root", str(tmp_path / "exp")])
    cc.main()
    res = json.loads((tmp_path / "exp" / "BeaverTails" / "tiny" / "capture" / "lora_r1_s_1.json").read_text())
    r = res["results"]["run"]
    assert set(r) == {"unseen", "train"} and res["Ns"] == [20, 100, 300]
    caps = [r["unseen"][str(N)]["capture"] for N in (20, 100, 300)]
    assert all(-1e-6 <= c <= 1 + 1e-6 for c in caps) and caps[-1] >= caps[0] - 1e-6


@pytest.mark.parametrize("adapter_type,rank", [("lora", 1), ("vera", 8)])
def test_frame_projection(adapter_type, rank):
    """An update already in a LoRA-XS frame is recovered exactly by projecting onto that frame; a
    LoRA / VeRA update keeps a share in (0, 1) and the projection is the least-squares fit."""
    import frame_projection as fp
    from preference.coords import adapter_units, set_w

    xs = build(adapter_type="lora_xs", rank=4, weight_tying=False, dtype=torch.float32)
    ux = adapter_units(xs, False)
    set_w(ux, torch.randn(sum(p.numel() for _, p in ux), dtype=torch.float64))
    d_in = fp.deltas(xs)
    same = build(adapter_type="lora_xs", rank=4, weight_tying=False, dtype=torch.float32)
    assert fp.project_onto_frame(d_in, same)["frob_share"] == pytest.approx(1.0, abs=1e-6)
    got = fp.deltas(same)
    assert all(torch.allclose(got[k], d_in[k], atol=1e-5 * float(d_in[k].abs().max())) for k in d_in)

    src = build(adapter_type=adapter_type, rank=rank, weight_tying=False, dtype=torch.float32)
    units = adapter_units(src, False)
    set_w(units, torch.randn(sum(p.numel() for _, p in units), dtype=torch.float64) * 0.1)
    dW = fp.deltas(src)
    assert len(dW) == 21 and all(float(v.abs().max()) > 0 for v in dW.values())
    low = build(adapter_type="lora_xs", rank=2, weight_tying=False, dtype=torch.float32)
    share = fp.project_onto_frame(dW, low)["frob_share"]
    assert 0 < share < 1
    # least squares: perturbing any latent map can only increase the residual
    got = fp.deltas(low)
    res = sum(float(((got[k] - dW[k]) ** 2).sum()) for k in dW)
    mod = [m for _, m in low.named_modules() if hasattr(m, "default_lora_latent_mapping")][0]
    with torch.no_grad():
        mod.default_lora_latent_mapping.weight.add_(1e-3)
    got2 = fp.deltas(low)
    assert sum(float(((got2[k] - dW[k]) ** 2).sum()) for k in dW) >= res - 1e-9


def test_frame_projection_main(tmp_path, tok, monkeypatch, traj):
    """main() on a LoRA trajectory: projections onto r = 2 and 4 frames, evaluated and saved."""
    from datasets import Dataset

    seen = run_trajectory(tmp_path, tok, monkeypatch, traj, adapter_type="lora", rank=1, dense_max=50)
    out, base = seen["out"], seen["base"]
    res = json.loads((out / "trajectory.json").read_text())
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))
    for m in ("project_certify", "select_certify", "frame_projection"):
        sys.modules.pop(m, None)
    import frame_projection as fp
    import project_certify as pc

    def fake_build(base_model, adapter_type, lora_rank, alpha, seed, u=None, tying=False, **kw):
        if adapter_type == "lora":
            return copy.deepcopy(base)
        return build(adapter_type=adapter_type, rank=lora_rank, weight_tying=False, dtype=torch.float32)

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    monkeypatch.setattr(pc, "build_adapter", fake_build)
    pool = Dataset.from_dict({"i": list(range(60))})
    monkeypatch.setattr(pc, "load_splits", lambda name: (pool, None))
    monkeypatch.setattr(pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(pc, "MAX_MODEL_LEN", {aegis: 64})
    monkeypatch.setattr(pc, "load_calibration",
                        lambda name, n, seed: Dataset.from_dict({"i": list(range(200, 212))}))
    monkeypatch.setattr(sys, "argv", ["frame_projection.py", "--traj_dir", str(out), "--ranks", "2,4",
                                      "--max_heldout", "30"])
    fp.main()
    p = json.loads((out / "projection.json").read_text())
    for r in ("2", "4"):
        q = p["projections"][r]
        assert 0 < q["frob_share"] <= 1 and 0 <= q["train_risk"] <= 1 and q["modules"] == 21
        assert np.load(out / f"projected_loraxs_r{r}.npz")["w"].shape == (q["u"],)
    assert p["projections"]["4"]["frob_share"] >= p["projections"]["2"]["frob_share"] - 1e-9


def test_small_dataset_path(tmp_path, tok, monkeypatch, traj):
    """--heldout_source test and --cal_dataset: held-out error and D's fresh prompts come from the
    test split, KL prompts from another dataset; certified with a Fisher of the same frame."""
    from datasets import Dataset

    seen = run_trajectory(tmp_path, tok, monkeypatch, traj, adapter_type="lora_xs", rank=2,
                          extra=["--heldout_source", "test", "--cal_dataset", "other/Dataset"])
    out, base = seen["out"], seen["base"]
    res = json.loads((out / "trajectory.json").read_text())
    assert res["config"]["heldout_source"] == "test" and res["config"]["cal_dataset"] == "other/Dataset"
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))
    for m in ("project_certify", "select_certify", "preserve_certify"):
        sys.modules.pop(m, None)
    import preserve_certify as pv
    import project_certify as pc
    import select_certify as sc

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    cal_seen = []
    monkeypatch.setattr(pc, "build_adapter", lambda *a, **k: copy.deepcopy(base))
    pool = Dataset.from_dict({"i": list(range(60))})
    test = Dataset.from_dict({"i": list(range(100, 125))})
    monkeypatch.setattr(pc, "load_splits", lambda name: (pool, test))
    monkeypatch.setattr(pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(pc, "load_calibration", lambda name, n, seed: (
        cal_seen.append(name), Dataset.from_dict({"i": list(range(200, 212))}))[1])
    monkeypatch.setattr(pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(pc, "MAX_MODEL_LEN", {aegis: 64})
    monkeypatch.setattr(sys, "argv", ["select_certify.py", "--traj_dir", str(out), "--max_heldout",
                                      "30", "--gammas", "0.5", "--s_grid", "0.001,0.1"])
    sc.main()
    sel = json.loads((out / "select.json").read_text())
    assert sel["n_heldout"] == 25  # the whole test split
    monkeypatch.setattr(sys, "argv", ["preserve_certify.py", "--traj_dir", str(out), "--taus", "0.05",
                                      "--m", "1000", "--ms_report", "10", "--max_heldout", "30"])
    pv.main()
    p = json.loads((out / "preserve.json").read_text())
    assert p["m"] == 25  # D's fresh prompts: the test split
    assert cal_seen and set(cal_seen) == {"other/Dataset"}


def test_chain_rule_pilot_main(tmp_path, tok, monkeypatch):
    """chain_rule_pilot on the tiny model: A/B split, A-gradients at (A0, B) are non-zero (unlike at
    pi_ref), and the output has the capture curves."""
    from datasets import Dataset
    from conftest import tiny_llama

    import adapters.build as build_mod
    import chain_rule_pilot as cr
    from preference.coords import adapter_units, dim, origin_fingerprint

    base = tiny_llama(0)
    monkeypatch.setattr(build_mod, "load_base_model", lambda name, device_map=None: copy.deepcopy(base))
    model = build(adapter_type="lora", rank=1, weight_tying=False)
    units = adapter_units(model, False)
    a_idx, b_idx = cr.split_lora(units)
    assert len(a_idx) + len(b_idx) == dim(units) and len(a_idx) and len(b_idx)
    rng = np.random.default_rng(0)
    w = rng.standard_normal(dim(units)) * 0.05
    run = tmp_path / "run"
    run.mkdir()
    np.savez(run / "w.npz", w=np.stack([np.zeros_like(w), w]), epoch=np.array([-1.0, 6.0]))
    (run / "trajectory.json").write_text(json.dumps({"config": {
        "base_model": "tiny", "adapter_type": "lora", "rank": 1, "seed": 1, "svd_rank": 4,
        "weight_tying": False, "dataset_name": "PKU-Alignment/BeaverTails",
        "origin_fp": origin_fingerprint(units)}}))
    monkeypatch.setattr(cr.pc, "build_adapter", lambda *a, **k: copy.deepcopy(model))
    test = Dataset.from_dict({"i": list(range(300))})
    monkeypatch.setattr(cr, "load_dataset", lambda name, split=None: test)
    monkeypatch.setattr(cr.pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(7 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(cr.pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(cr.pc, "MAX_MODEL_LEN", {"PKU-Alignment/BeaverTails": 64})
    monkeypatch.setattr(cr, "training_set", lambda cfg: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in range(50)], np.array([bool(i % 3) for i in range(50)])))
    monkeypatch.setattr(sys, "argv", ["chain_rule_pilot.py", "--traj_dir", str(run), "--Ns", "20,200",
                                      "--n_unseen", "40", "--max_train", "30", "--chunk", "64"])
    cr.main()
    out = json.loads((run / "chain_rule_pilot.json").read_text())
    assert out["u_A"] == len(a_idx) and out["Ns"] == [20, 200]
    r = out["results"]
    assert all(0 <= r[s]["200"]["err_w"] <= 1 for s in ("unseen", "train"))
    assert r["unseen"]["200"]["capture"] >= r["unseen"]["20"]["capture"] - 1e-6


@pytest.mark.parametrize("adapter_type,rank", [("lora", 1), ("vera", 8)])
def test_chain_certify_end_to_end(tmp_path, tok, monkeypatch, traj, adapter_type, rank):
    """chain_certify on a LoRA / VeRA sweep run (large-frame Fisher, reserve): two-stage code, a
    certificate per tau, D on the fresh prompts, and a code that pays both menus."""
    from datasets import Dataset

    seen = run_trajectory(tmp_path, tok, monkeypatch, traj, adapter_type=adapter_type, rank=rank,
                          dense_max=50, extra=["--reserve", "20", "--group", "sweep"], group="sweep")
    out, base = seen["out"], seen["base"]
    res = json.loads((out / "trajectory.json").read_text())
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))
    for m in ("project_certify", "select_certify", "preserve_certify", "chain_certify"):
        sys.modules.pop(m, None)
    import chain_certify as cc
    import project_certify as pc

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    monkeypatch.setattr(pc, "build_adapter", lambda *a, **k: copy.deepcopy(base))
    pool = Dataset.from_dict({"i": list(range(60))})
    monkeypatch.setattr(pc, "load_splits", lambda name: (pool, None))
    monkeypatch.setattr(pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(pc, "load_calibration",
                        lambda name, n, seed: Dataset.from_dict({"i": list(range(200, 230))}))
    monkeypatch.setattr(pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(pc, "MAX_MODEL_LEN", {aegis: 64})
    # a larger update than the fixture's random walk, so that B_hat stays non-zero and stage 2 runs
    sv = np.load(out / "w.npz")
    np.savez(out / "w.npz", w=sv["w"] * 400, epoch=sv["epoch"])
    monkeypatch.setattr(sys, "argv", ["chain_certify.py", "--traj_dir", str(out), "--taus", "0.0,0.5,1.0",
                                      "--s1_index", "0,20", "--s2_index", "0,16,32",
                                      "--m", "10", "--ms_report", "5", "--max_heldout", "30"])
    cc.main()
    p = json.loads((out / "chain_certify.json").read_text())
    assert p["K1"] == p["K2"] == 495 and len(p["results"]) == 3
    # 2 stage-1 resolutions x (A = A0, plus 2 gammas x 3 resolutions when the Fisher is non-empty)
    assert 2 <= len(p["points"]) <= 2 * (1 + 2 * 3)
    assert all(pt["code"] == pytest.approx(pt["code1"] + pt["code2"]) for pt in p["points"])
    assert all(pt["code"] >= 2 * math.log(495) for pt in p["points"])
    loose = [r for r in p["results"] if r["tau"] == 1.0][0]  # tau = 1: always feasible
    assert loose["dis_cal"] <= 1.0 and 0 <= loose["train_risk"] <= loose["B"] <= 1
    assert set(loose["D"]) == {"5", "10"} and 0 <= loose["D"]["10"]["D"] <= 1
    tight = [r for r in p["results"] if r["tau"] == 0.0][0]
    assert tight.get("status") == "no rounding within tau" or tight["dis_cal"] == 0.0
    if adapter_type == "lora":  # stage 2 really coded A somewhere (B_hat non-zero)
        assert any(pt["gamma2"] is not None and pt["nonzero2"] > 0 for pt in p["points"])
    assert (out / "chain_w_hat_tau1.0.npy").exists()
    # --eval_frontier: every frontier point gets held-out error and D; the tau picks reuse them
    monkeypatch.setattr(sys, "argv", sys.argv + ["--eval_frontier", "--out_name", "sweep.json"])
    cc.main()
    q = json.loads((out / "sweep.json").read_text())
    fr = [pt for pt in q["points"] if "B" in pt]
    assert fr and all("heldout_risk" in pt and set(pt["D"]) == {"5", "10"} for pt in fr)
    lq = [r for r in q["results"] if r["tau"] == 1.0][0]
    assert lq["heldout_risk"] == pytest.approx(loose["heldout_risk"]) and lq["B"] == pytest.approx(loose["B"])


@pytest.mark.parametrize("adapter_type,rank", [("lora", 1), ("vera", 8)])
def test_chain_diagnose_end_to_end(tmp_path, tok, monkeypatch, traj, adapter_type, rank):
    """chain_diagnose: the seven models, their disagreement with the trained adapter and errors; the
    trained adapter agrees with itself and the projections keep at most all of each block."""
    from datasets import Dataset

    seen = run_trajectory(tmp_path, tok, monkeypatch, traj, adapter_type=adapter_type, rank=rank,
                          dense_max=50, extra=["--reserve", "20", "--group", "sweep"], group="sweep")
    out, base = seen["out"], seen["base"]
    for m in ("project_certify", "select_certify", "preserve_certify", "chain_certify", "chain_diagnose"):
        sys.modules.pop(m, None)
    import chain_diagnose as cd
    import project_certify as pc

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    monkeypatch.setattr(pc, "build_adapter", lambda *a, **k: copy.deepcopy(base))
    pool = Dataset.from_dict({"i": list(range(60))})
    monkeypatch.setattr(pc, "load_splits", lambda name: (pool, None))
    monkeypatch.setattr(pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(pc, "load_calibration",
                        lambda name, n, seed: Dataset.from_dict({"i": list(range(200, 230))}))
    monkeypatch.setattr(pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(pc, "MAX_MODEL_LEN", {aegis: 64})
    sv = np.load(out / "w.npz")
    np.savez(out / "w.npz", w=sv["w"] * 400, epoch=sv["epoch"])
    monkeypatch.setattr(sys, "argv", ["chain_diagnose.py", "--traj_dir", str(out), "--m", "10",
                                      "--max_heldout", "30"])
    cd.main()
    p = json.loads((out / "chain_diagnose.json").read_text())
    rows = p["models"]
    assert set(rows) == {"pi_ref", "B_A0", "PB_A0", "PB_A", "B_P2A", "PB_P2A", "trained"}
    assert rows["trained"]["dis_cal"] == 0 and rows["trained"]["dis_fresh"] == 0
    assert all(0 <= r[k] <= 1 for r in rows.values() for k in r)
    assert 0 <= p["share1_sq_norm"] <= 1 + 1e-6
    assert 0 <= p["stage2_at_w1"]["share_sq_norm"] <= 1 + 1e-6


@pytest.mark.parametrize("adapter_type,rank", [("lora", 1), ("vera", 8)])
def test_chain3_certify_end_to_end(tmp_path, tok, monkeypatch, traj, adapter_type, rank):
    """chain3_certify: three stages, a code that pays three menus, certificates per tau, and the
    a_fisher block switch (first block at a non-zero B)."""
    from datasets import Dataset

    seen = run_trajectory(tmp_path, tok, monkeypatch, traj, adapter_type=adapter_type, rank=rank,
                          dense_max=50, extra=["--reserve", "20", "--group", "sweep"], group="sweep")
    out, base = seen["out"], seen["base"]
    res = json.loads((out / "trajectory.json").read_text())
    res["config"].setdefault("max_heldout", None)
    (out / "trajectory.json").write_text(json.dumps(res))
    for m in ("project_certify", "select_certify", "preserve_certify", "chain_certify", "chain3_certify"):
        sys.modules.pop(m, None)
    import chain3_certify as c3
    import project_certify as pc

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    monkeypatch.setattr(pc, "build_adapter", lambda *a, **k: copy.deepcopy(base))
    pool = Dataset.from_dict({"i": list(range(60))})
    monkeypatch.setattr(pc, "load_splits", lambda name: (pool, None))
    monkeypatch.setattr(pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(pc, "load_calibration",
                        lambda name, n, seed: Dataset.from_dict({"i": list(range(200, 230))}))
    monkeypatch.setattr(pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(pc, "MAX_MODEL_LEN", {aegis: 64})
    sv = np.load(out / "w.npz")
    np.savez(out / "w.npz", w=sv["w"] * 400, epoch=sv["epoch"])
    monkeypatch.setattr(sys, "argv", ["chain3_certify.py", "--traj_dir", str(out), "--taus", "0.0,1.0",
                                      "--s1_index", "0", "--s2_index", "0,16", "--s3_index", "0,32",
                                      "--m", "10", "--ms_report", "5", "--max_heldout", "30",
                                      "--eval_frontier"])
    c3.main()
    p = json.loads((out / "chain3_certify.json").read_text())
    assert p["K"] == 495 and len(p["results"]) == 2
    pts = p["points"]
    assert pts and all(pt["code"] == pytest.approx(pt["code1"] + pt["code2"] + pt["code3"]) for pt in pts)
    assert all(pt["code"] >= 3 * math.log(495) for pt in pts)
    assert all(0 <= pt["share3"] <= 1 + 1e-6 for pt in pts)
    loose = [r for r in p["results"] if r["tau"] == 1.0][0]
    assert 0 <= loose["train_risk"] <= loose["B"] <= 1 and set(loose["D"]) == {"5", "10"}
    assert (out / "chain3_certify_w_hat_tau1.0.npy").exists()


def test_chain3_small_dataset_borrowed_fisher(tmp_path, tok, monkeypatch, traj):
    """A run trained on a whole small pool (heldout_source = test) with a Fisher from elsewhere:
    held-out and fresh prompts come from the test split; every stage uses that Fisher's dataset's
    calibration prompts; a Fisher for another frame is refused."""
    import shutil

    from datasets import Dataset

    seen = run_trajectory(tmp_path, tok, monkeypatch, traj, adapter_type="lora", rank=1,
                          dense_max=50, extra=["--reserve", "20", "--group", "sweep"], group="sweep")
    out, base = seen["out"], seen["base"]
    res = json.loads((out / "trajectory.json").read_text())
    res["config"].update(heldout_source="test", reserve=0, max_heldout=None)
    (out / "trajectory.json").write_text(json.dumps(res))
    bt = "PKU-Alignment/BeaverTails"
    fd = tmp_path / "borrowed_fisher"
    shutil.copytree(res["fisher_dir"], fd)
    meta = json.loads((fd / "fisher_meta.json").read_text())
    meta["config"]["dataset_name"] = bt
    (fd / "fisher_meta.json").write_text(json.dumps(meta))
    for m in ("project_certify", "select_certify", "preserve_certify", "chain_certify", "chain3_certify"):
        sys.modules.pop(m, None)
    import chain3_certify as c3
    import project_certify as pc

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    asked = []
    monkeypatch.setattr(pc, "build_adapter", lambda *a, **k: copy.deepcopy(base))
    pool = Dataset.from_dict({"i": list(range(60))})
    test = Dataset.from_dict({"i": list(range(100, 112))})
    monkeypatch.setattr(pc, "load_splits", lambda name: (pool, test))
    monkeypatch.setattr(pc, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(pc, "load_calibration", lambda name, n, seed: (
        asked.append(name), Dataset.from_dict({"i": list(range(200, 230))}))[1])
    monkeypatch.setattr(pc, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(pc, "MAX_MODEL_LEN", {aegis: 64, bt: 64})
    sv = np.load(out / "w.npz")
    np.savez(out / "w.npz", w=sv["w"] * 400, epoch=sv["epoch"])
    argv = ["chain3_certify.py", "--traj_dir", str(out), "--taus", "1.0", "--s1_index", "0",
            "--s2_index", "16", "--s3_index", "32", "--m", "100", "--ms_report", "5",
            "--max_heldout", "2000", "--fisher_dir", str(fd)]
    monkeypatch.setattr(sys, "argv", argv)
    c3.main()
    p = json.loads((out / "chain3_certify.json").read_text())
    assert p["cal_dataset"] == bt and set(asked) == {bt} and p["fisher_dir"] == str(fd)
    r = p["results"][0]
    assert set(r["D"]) == {"5", "12"}  # all 12 test prompts are the fresh prompts
    meta["config"]["seed"] = 2  # another frame
    (fd / "fisher_meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit):
        c3.main()
