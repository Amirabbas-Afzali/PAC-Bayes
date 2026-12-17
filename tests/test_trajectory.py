"""train_trajectory.py on a tiny judge: training replaced by a random walk recorded through the same
callback, vLLM by a fake judge; quantisation, KL, certificates and the output file are real."""

import copy
import json
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import build
from datasets import Dataset


@pytest.fixture
def traj(monkeypatch):
    import importlib.machinery

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__spec__ = importlib.machinery.ModuleSpec("vllm", None)
    fake_vllm.SamplingParams = lambda **kw: SimpleNamespace(**kw)
    fake_vllm.LLM = object
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    for m in ("train_trajectory", "utils.inference"):
        sys.modules.pop(m, None)
    import train_trajectory

    yield train_trajectory
    for m in ("train_trajectory", "utils.inference"):
        sys.modules.pop(m, None)


def test_trajectory_end_to_end(tmp_path, tok, monkeypatch, traj):
    run_trajectory(tmp_path, tok, monkeypatch, traj)


def test_trajectory_with_reserve(tmp_path, tok, monkeypatch, traj):
    """n-sweep mode: held-out = the reserve's labelled half, output under --group."""
    from preference.subsample import reserve_split

    seen = run_trajectory(tmp_path, tok, monkeypatch, traj,
                          extra=["--reserve", "20", "--group", "sweep"], group="sweep")
    assert seen["n_heldout"] == len(reserve_split(60, 20, 0)[0]) == 10


def run_trajectory(tmp_path, tok, monkeypatch, traj, extra=(), group="trajectory",
                   adapter_type="lora_xs", rank=2, dense_max=None):
    """dense_max: store only the calibration gradients when u exceeds it (large-frame path)."""
    from adapters.build import adapter_tag
    from preference.coords import adapter_units, dim, set_w

    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    base = build(adapter_type=adapter_type, rank=rank, weight_tying=False, dtype=torch.float32)
    units0 = adapter_units(base, False)
    u = dim(units0)
    rng = np.random.default_rng(0)
    from preference.fisher import reference_fisher

    cal_prompts = [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in range(200, 212)]
    F, G, l0, _ = reference_fisher(copy.deepcopy(base), tok, cal_prompts, False, batch_size=4,
                                   dense_max=dense_max)
    fdir = tmp_path / "fisher"
    fdir.mkdir()
    if F is not None:  # as compute_fisher.py writes it
        np.savez_compressed(fdir / "fisher.npz", F=F, G=G, l0=l0)
    else:
        np.savez(fdir / "fisher.npz", G=G, l0=l0)
    from preference.coords import origin_fingerprint

    (fdir / "fisher_meta.json").write_text(json.dumps({"config": {
        "base_model": "tiny", "adapter_type": adapter_type, "rank": rank, "seed": 1,
        "origin_fp": origin_fingerprint(units0)}}))

    pool = Dataset.from_dict({"i": list(range(60))})
    test = Dataset.from_dict({"i": list(range(100, 110))})
    monkeypatch.setattr(traj, "load_splits", lambda name: (pool, test))
    monkeypatch.setattr(traj, "judge_prompts", lambda ds, m, d: (
        [f"<bos> w{i % 40} w{(3 * i) % 40}" for i in ds["i"]], [bool(i % 2) for i in ds["i"]]))
    monkeypatch.setattr(traj, "load_calibration", lambda name, n, seed: Dataset.from_dict({"i": list(range(200, 212))}))
    monkeypatch.setattr(traj, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(traj, "max_token_length", lambda *a: 32)
    monkeypatch.setattr(traj, "MAX_MODEL_LEN", {aegis: 64})
    masters = []

    def fake_merge(m, base, tmp):
        # like Lamb's merge_and_save: whatever it is handed is consumed (its tensors emptied), and
        # it must never be handed the master model the script keeps evaluating
        assert all(m is not x for x in masters)
        with torch.no_grad():
            for p in m.parameters():
                p.data = torch.empty(0)
        return tmp

    monkeypatch.setattr(traj, "merge_and_save", fake_merge)
    seen = {}

    def fake_train(*a, callbacks=None, **k):
        model = copy.deepcopy(base)
        masters.append(model)
        units = adapter_units(model, False)
        cb = callbacks[0]
        cb.on_train_begin(None, None, None, model=model)
        w = np.zeros(u)
        for e in range(1, 5):
            w = w + 0.002 * rng.standard_normal(u)
            set_w(units, torch.tensor(w))
            cb.on_epoch_end(None, SimpleNamespace(epoch=float(e)), None, model=model)
        seen["train_n"] = len(a[2])
        return model, None

    monkeypatch.setattr(traj, "train_model", fake_train)

    def fake_losses(path, ps, labels, max_len, dataset):
        seen.setdefault("calls", 0)
        seen["calls"] += 1
        return [float(j % 3 == 0) for j in range(len(ps))]

    monkeypatch.setattr(traj, "zero_one_losses", fake_losses)
    monkeypatch.setattr(sys, "argv", [
        "train_trajectory.py", "--base_model", "tiny", "--dataset_name", aegis,
        "--adapter_type", adapter_type, "--rank", str(rank), "--n_train", "20", "--train_epochs", "4",
        "--bits", "3,8", "--fisher_dir", str(fdir), "--output_root", str(tmp_path / "exp"), *extra])
    traj.main()

    out = (tmp_path / "exp" / aegis.split("/")[-1] / "tiny" / group
           / f"{adapter_tag(adapter_type, rank)}_n_20_e4_s_1")
    seen["out"], seen["base"] = out, base
    res = json.loads((out / "trajectory.json").read_text())
    rows = res["rows"]
    seen["n_heldout"] = rows[0]["n_heldout"]
    assert seen["train_n"] == 20
    assert len(rows) == 6 * 2 and seen["calls"] == 12  # pi_ref, initial, 4 epochs x 2 bit widths
    assert [r["epoch"] for r in rows if r["bits"] == 8] == [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    ref = [r for r in rows if r["epoch"] == -1.0]
    assert all(abs(r["kl_true"]) < 1e-12 for r in ref)
    w = np.load(out / "w.npz")["w"]
    assert w.shape == (6, u) and not w[0].any()
    if F is None:  # large frame: no dense certificates, the rest as for LoRA-XS
        assert all(r["codes"] == {} for r in rows)
        assert all(r["n"] == 20 and r["train_risk"] >= 0 for r in rows)
        return seen
    assert all(r["half_wFw"] == 0 for r in ref)
    # at pi_ref (q = 0, each code with its best scale) the isotropic code is the shortest: the
    # divergence code's excess is the AM-GM gap of the eigenvalues of I + kappa F / mean_eig
    for r in ref:
        iso = r["codes"]["gauss_k0"]["code_nats"]
        assert all(r["codes"][k]["code_nats"] >= iso - 1e-6 for k in ("gauss_k1", "gauss_k10", "gauss_k100"))
        assert all(r["codes"][k]["bound"] < 1 for k in r["codes"] if k != "uniform")
    r8 = [r for r in rows if r["bits"] == 8 and r["epoch"] > 0]
    assert all(r["kl_true"] > 0 for r in r8)
    # 8 bits, small steps, the model's own Fisher on the same prompts: Lemma 1, KL ~ 1/2 w^T F w
    assert 0.7 < r8[0]["kl_true"] / r8[0]["half_wFw"] < 1.4
    for r in rows:
        assert r["n"] == 20 and r["n_heldout"] == (10 if extra else 40) and r["n_test"] == 10
        for v in r["codes"].values():
            assert r["train_risk"] <= v["bound"] <= 1
    return seen


def test_recertify_reproduces_and_updates(tmp_path, tok, monkeypatch, traj):
    """recertify_trajectory.py recomputes the same certificates from w.npz (same code -> same
    numbers) and keeps the previous file."""
    test_trajectory_end_to_end(tmp_path, tok, monkeypatch, traj)
    import recertify_trajectory

    out = next((tmp_path / "exp").rglob("trajectory.json")).parent
    before = json.loads((out / "trajectory.json").read_text())
    monkeypatch.setattr(sys, "argv", ["x", "--traj_dir", str(out)])
    recertify_trajectory.main()
    after = json.loads((out / "trajectory.json").read_text())
    assert (out / "trajectory.prev.json").exists()
    for a, b in zip(before["rows"], after["rows"]):
        for k in a["codes"]:
            assert abs(a["codes"][k]["bound"] - b["codes"][k]["bound"]) < 1e-12
