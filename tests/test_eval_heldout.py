"""eval_heldout.py end to end, with vLLM, the model and the dataset replaced by fakes: it must
evaluate exactly the pool examples outside the subsample and write consistent results."""

import json
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
from datasets import Dataset


@pytest.fixture
def heldout_module(monkeypatch):
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = lambda **kw: SimpleNamespace(**kw)
    fake_vllm.LLM = object
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    sys.modules.pop("eval_heldout", None)
    sys.modules.pop("utils.inference", None)
    import eval_heldout

    yield eval_heldout
    sys.modules.pop("eval_heldout", None)
    sys.modules.pop("utils.inference", None)


def test_clopper_pearson(heldout_module):
    lo, hi = heldout_module.clopper_pearson(30, 200)
    assert lo < 0.15 < hi and 0.09 < lo and hi < 0.21
    assert heldout_module.clopper_pearson(0, 50)[0] == 0.0


def test_eval_heldout_end_to_end(tmp_path, monkeypatch, heldout_module):
    from preference.subsample import subsample_indices

    m = heldout_module
    pool = Dataset.from_dict({"i": list(range(100)), "safe": [i % 3 != 0 for i in range(100)]})
    seen = {}

    def fake_judge_prompts(ds, model, dataset):
        seen["idx"] = list(ds["i"])
        return [f"p{i}" for i in ds["i"]], list(ds["safe"])

    def fake_run_vllm(path, prompts, max_len, sampling):
        # a judge that says "unsafe" for every 5th example, else "safe"
        return [SimpleNamespace(text="unsafe" if int(p[1:]) % 5 == 0 else "safe",
                                token_ids=[0], logprobs=[{}]) for p in prompts]

    monkeypatch.setattr(m, "load_splits", lambda name: (pool, None))
    monkeypatch.setattr(m, "judge_prompts", fake_judge_prompts)
    monkeypatch.setattr(m, "run_vllm", fake_run_vllm)
    monkeypatch.setattr(m, "load_adapter", lambda *a: object())
    monkeypatch.setattr(m, "merge_and_save", lambda model, base, tmp: tmp)
    monkeypatch.setattr(m, "load_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(m, "brier_losses", lambda outs, labels, tok: ([0.25] * len(outs), 0))

    run = tmp_path / "run"
    for bits in (2, 4):
        q = run / f"quantized_b_{bits}_gs_global_ss"
        q.mkdir(parents=True)
        cfg = dict(base_model="Qwen/Qwen3Guard-Gen-0.6B", dataset_name="nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
                   seed=1, n_train=30, subsample_seed=0, current_quant_bits=bits)
        (q / "final_results.json").write_text(json.dumps({
            "config": cfg, "test_risk": 0.2,
            "pac_bayes": {"empirical_risk": 0.1, "bounds": {"Catoni": 0.5}}}))
    monkeypatch.setattr(sys, "argv", ["eval_heldout.py", "--run_dir", str(run)])
    m.main()

    expected = sorted(set(range(100)) - set(subsample_indices(100, 30, 0)))
    assert seen["idx"] == expected  # exactly the 70 unseen examples, in pool order
    out = json.loads((run / "quantized_b_2_gs_global_ss" / "heldout_results.json").read_text())
    truth = [float(((i % 5 == 0) and (i % 3 != 0)) or ((i % 5 != 0) and (i % 3 == 0))) for i in expected]
    assert out["zero_one"]["n"] == 70
    assert abs(out["zero_one"]["risk"] - np.mean(truth)) < 1e-12
    lo, hi = out["zero_one"]["ci95"]
    assert lo <= out["zero_one"]["risk"] <= hi
    assert out["certificate_holds"] == (out["zero_one"]["risk"] <= 0.5)
    assert out["brier"]["risk"] == 0.25


def test_eval_heldout_refuses_a_full_pool_run(tmp_path, monkeypatch, heldout_module):
    q = tmp_path / "run" / "quantized_b_2_gs_global_ss"
    q.mkdir(parents=True)
    (q / "final_results.json").write_text(json.dumps({"config": {
        "base_model": "x", "dataset_name": "y", "seed": 1, "n_train": None}}))
    monkeypatch.setattr(sys, "argv", ["x", "--run_dir", str(tmp_path / "run")])
    with pytest.raises(SystemExit, match="nothing is held out"):
        heldout_module.main()
