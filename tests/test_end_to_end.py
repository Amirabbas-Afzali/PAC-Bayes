"""The whole chain on a tiny judge: Lamb's quantiser -> a run directory like run_pipeline.py's ->
Fisher -> certify_preference.py and compute_fisher.py's checks."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import build, prompts

from preference.coords import adapter_units, dim, get_w, set_w
from preference.diagnostics import adapter_kl, lemma1_curve, reference_check, split_half
from preference.fisher import fisher_from_gradients, reference_fisher

SEED, U, SVD = 1, 2, 4


def make_run(tmp_path, tok, bits_list=(2, 4)):
    """A run dir with quantised LoRA-GT adapters, as run_pipeline.py lays it out."""
    from bounds import hypothesis_bits, pac_bayes_bounds
    from quantisation import quantise_tinylora

    run_dir = tmp_path / "run"
    rng = np.random.default_rng(0)
    for bits in bits_list:
        model = build(u=U, rank=SVD, weight_tying=True, seed=SEED, dtype=torch.bfloat16)
        units = adapter_units(model, True)
        set_w(units, torch.tensor(rng.standard_normal(dim(units)) * 0.05))  # "trained" v
        qdir = run_dir / f"quantized_b_{bits}_gs_global_ss"
        cert = qdir / f"quantized_adapter_{bits}bit"
        cert.mkdir(parents=True)
        details = quantise_tinylora(model, bits, True, True, str(cert))
        losses = (rng.uniform(size=500) < 0.15).astype(float)
        cfg = dict(base_model="tiny-llama", dataset_name="tiny", adapter_type="tiny_lora",
                   rank=U, svd_rank=SVD, weight_tying=True, global_scale=True, seed=SEED,
                   current_quant_bits=bits)
        results = {"config": cfg, "compression_details": details,
                   "pac_bayes": pac_bayes_bounds(losses, hypothesis_bits(details, SEED), 0.05),
                   "test_risk": 0.16, "n_test": 100}
        (qdir / "final_results.json").write_text(json.dumps(results))
    return run_dir


def make_fisher(tmp_path, tok, n=40):
    model = build(u=U, rank=SVD, weight_tying=True, seed=SEED, dtype=torch.float32)
    F, G, l0, units = reference_fisher(model, tok, prompts(n, seed=11), True, batch_size=8)
    fdir = tmp_path / "fisher"
    fdir.mkdir()
    np.savez_compressed(fdir / "fisher.npz", F=F, G=G, l0=l0)
    cfg = dict(base_model="tiny-llama", dataset_name="tiny", adapter_type="tiny_lora",
               rank=U, svd_rank=SVD, weight_tying=True, seed=SEED)
    (fdir / "fisher_meta.json").write_text(json.dumps({"config": cfg}))
    return fdir, model, units, F, G, l0


def test_certify_preference_end_to_end(tmp_path, tok, monkeypatch, capsys):
    import certify_preference

    run_dir = make_run(tmp_path, tok)
    fdir, *_ = make_fisher(tmp_path, tok)
    monkeypatch.setattr(sys, "argv", ["certify_preference.py", "--run_dir", str(run_dir),
                                      "--fisher_dir", str(fdir)])
    certify_preference.main()
    printed = capsys.readouterr().out
    for bits in (2, 4):
        path = run_dir / f"quantized_b_{bits}_gs_global_ss" / "preference_results.json"
        res = json.loads(path.read_text())
        for name, b in res["bounds"]["zero_one"].items():
            assert res["empirical_risk"]["zero_one"] <= b <= 1, (name, b)
        assert res["code_nats"]["gauss_pref"] <= res["code_nats"]["gauss_iso"] + np.log(40) + 1e-9
        i = res["interpretation"]
        assert i["continuous_pref"]["q_code_nats"] <= i["continuous_iso"]["q_code_nats"] + 1e-9
        assert res["u"] == 3 * U
    assert "pref" in printed


def test_certify_refuses_a_fisher_from_another_frame(tmp_path, tok, monkeypatch):
    import certify_preference

    run_dir = make_run(tmp_path, tok, bits_list=(4,))
    fdir, *_ = make_fisher(tmp_path, tok)
    meta = json.loads((fdir / "fisher_meta.json").read_text())
    meta["config"]["seed"] = 2
    (fdir / "fisher_meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(sys, "argv", ["x", "--run_dir", str(run_dir), "--fisher_dir", str(fdir)])
    with pytest.raises(SystemExit, match="another frame"):
        certify_preference.main()


def test_fisher_checks_on_a_trained_adapter(tmp_path, tok):
    """compute_fisher.py's checks: reference, Lemma 1 curve, split halves, true KL of w*."""
    import compute_fisher

    run_dir = make_run(tmp_path, tok, bits_list=(4,))
    _, model, units, F, G, l0 = make_fisher(tmp_path, tok, n=64)
    ps = prompts(64, seed=11)
    args = SimpleNamespace(base_model="tiny-llama", adapter_type="tiny_lora", rank=U,
                           svd_rank=SVD, weight_tying=True, seed=SEED)
    (label, w), = compute_fisher.trained_adapters(str(run_dir), args)
    assert len(w) == len(F)

    ref = reference_check(model, units, tok, ps[:8])
    assert ref["max_abs_diff"] < 1e-5

    m = 32
    F_sub = fisher_from_gradients(G[:m], l0[:m])
    np.testing.assert_allclose(F_sub, fisher_from_gradients(G[:m], l0[:m]))
    curve = lemma1_curve(model, units, tok, ps[:m], F_sub, l0[:m],
                         {"top": np.linalg.eigh(F_sub)[1][:, -1]}, kl_levels=(1e-6, 1e-4))
    assert abs(curve["top"]["curve"][0]["ratio"] - 1) < 0.05
    assert np.abs(get_w(units).numpy()).max() == 0  # checks restore w

    sh = split_half(G, l0)
    assert sh["N"] == 64 and all(r["rel_frobenius"] >= 0 for r in sh["subsets"])

    akl = adapter_kl(model, units, tok, ps[:m], l0[:m], F_sub, w)
    assert akl["true_kl"] > 0 and akl["half_wFw"] > 0


def test_split_half_error_shrinks_like_one_over_sqrt_n():
    rng = np.random.default_rng(0)
    G = rng.standard_normal((8192, 6)) * np.array([3, 2, 1, 0.5, 0.2, 0.1])
    l0 = rng.standard_normal(8192)
    rows = split_half(G, l0)["subsets"]
    sizes = np.array([r["subset_size"] for r in rows])
    errs = np.array([r["rel_frobenius"] for r in rows])
    slope = np.polyfit(np.log(sizes), np.log(errs), 1)[0]
    assert -0.7 < slope < -0.3, slope


def test_compute_fisher_main_runs(tmp_path, tok, monkeypatch):
    """compute_fisher.py's main(), with only the downloads replaced by the tiny model and prompts."""
    import copy

    from conftest import tiny_llama

    import adapters.build as build_mod
    import compute_fisher

    run_dir = make_run(tmp_path, tok, bits_list=(4,))
    base = tiny_llama(0)
    monkeypatch.setattr(build_mod, "load_base_model", lambda name, device_map=None: copy.deepcopy(base))
    monkeypatch.setattr(compute_fisher, "load_calibration", lambda name, n, seed: list(range(48)))
    monkeypatch.setattr(compute_fisher, "judge_prompts",
                        lambda rows, m, d: (prompts(len(rows), seed=11), [True] * len(rows)))
    monkeypatch.setattr(compute_fisher, "load_tokenizer", lambda name, **kw: tok)
    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    monkeypatch.setattr(sys, "argv", [
        "compute_fisher.py", "--base_model", "tiny-llama", "--dataset_name", aegis,
        "--adapter_type", "tiny_lora", "--rank", str(U), "--svd_rank", str(SVD), "--weight_tying",
        "--seed", str(SEED), "--batch_size", "4", "--checks", "--n_check", "32",
        "--add_special_tokens", "0", "--output_root", str(tmp_path / "exp"),
        "--adapter_runs", str(run_dir)])
    compute_fisher.main()

    out = tmp_path / "exp" / aegis.split("/")[-1] / "tiny-llama" / "fisher" / f"tinylora_u{U}_svdr{SVD}_tied_s_{SEED}"
    meta = json.loads((out / "fisher_meta.json").read_text())
    data = np.load(out / "fisher.npz")
    assert data["F"].shape == (3 * U, 3 * U) and data["G"].shape == (48, 3 * U)
    checks = meta["checks"]
    assert checks["reference"]["max_abs_diff"] < 1e-5
    assert set(checks["lemma1"]) == {"top_eigvec", "median_eigvec", "random"}
    curve = checks["lemma1"]["top_eigvec"]["curve"]
    assert curve[0]["target_kl"] == 1e-6 and abs(curve[0]["ratio"] - 1) < 0.05
    assert len(checks["adapters"]) == 1
    assert 0 <= checks["bfloat16_rel_error"] < 0.5
    # the Fisher it saved is the one this test computes directly
    model = build(u=U, rank=SVD, weight_tying=True, seed=SEED, dtype=torch.float32)
    F, *_ = reference_fisher(model, tok, prompts(48, seed=11), True, batch_size=4)
    np.testing.assert_allclose(data["F"], F, rtol=1e-5, atol=1e-8)


def test_collect_results(tmp_path, tok, monkeypatch, capsys):
    import certify_preference
    import collect_results

    root = tmp_path / "root"
    run_dir = make_run(tmp_path, tok)
    root.mkdir()
    run_dir.rename(root / "tinylora_u2_svdr4_tied_n_500_s_1")
    for qd in (root / "tinylora_u2_svdr4_tied_n_500_s_1").glob("quantized_b_*"):
        res = json.loads((qd / "final_results.json").read_text())
        res["config"]["n_train"] = 500
        (qd / "final_results.json").write_text(json.dumps(res))
    fdir, *_ = make_fisher(tmp_path, tok)
    monkeypatch.setattr(sys, "argv", ["x", "--run_dir", str(root / "tinylora_u2_svdr4_tied_n_500_s_1"),
                                      "--fisher_dir", str(fdir)])
    certify_preference.main()
    out = tmp_path / "summary.csv"
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(root), "--out", str(out)])
    collect_results.main()
    import csv
    table = list(csv.DictReader(open(out)))
    assert [int(r["bits"]) for r in table] == [2, 4]
    assert all(int(r["n"]) == 500 and int(r["u"]) == 3 * U for r in table)
    assert all(float(r["train_risk"]) <= float(r["bound_pref"]) <= 1 for r in table)


def test_compute_fisher_main_lora_xs(tmp_path, tok, monkeypatch):
    """The LoRA-XS frame (scripts/isambard/06_fisher_loraxs.sh): no weight tying, r x r per module."""
    import copy

    from conftest import tiny_llama

    import adapters.build as build_mod
    import compute_fisher

    base = tiny_llama(0)
    monkeypatch.setattr(build_mod, "load_base_model", lambda name, device_map=None: copy.deepcopy(base))
    monkeypatch.setattr(compute_fisher, "load_calibration", lambda name, n, seed: list(range(24)))
    monkeypatch.setattr(compute_fisher, "judge_prompts",
                        lambda rows, m, d: (prompts(len(rows), seed=3), [True] * len(rows)))
    monkeypatch.setattr(compute_fisher, "load_tokenizer", lambda name, **kw: tok)
    aegis = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    monkeypatch.setattr(sys, "argv", [
        "compute_fisher.py", "--base_model", "tiny-llama", "--dataset_name", aegis,
        "--adapter_type", "lora_xs", "--rank", "2", "--seed", "1", "--batch_size", "1",
        "--gradient_checkpointing", "--checks", "--n_check", "16", "--add_special_tokens", "0",
        "--output_root", str(tmp_path / "exp")])
    compute_fisher.main()
    out = tmp_path / "exp" / aegis.split("/")[-1] / "tiny-llama" / "fisher" / "loraxs_r2_s_1"
    meta = json.loads((out / "fisher_meta.json").read_text())
    assert meta["spectrum"]["u"] == 3 * 7 * 4  # layers x modules x r^2
    assert meta["checks"]["reference"]["max_abs_diff"] < 1e-5
    assert 1 <= meta["spectrum"]["k90"] <= meta["spectrum"]["k99"] <= 84
