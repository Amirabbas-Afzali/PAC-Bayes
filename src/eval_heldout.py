"""0-1 and Brier risk of a subsampled run's quantised adapters on the pool examples it never saw.

    uv run python src/eval_heldout.py --run_dir experiments/<dataset>/<model>/<run with --n_train>

A run trained and certified on n examples of the training pool (run_pipeline.py --n_train) leaves
pool_size - n examples unused. They are an independent sample from the same distribution as S, so
their error estimates the risk R(w*) that the certificate bounds, unlike the dataset's test split,
which may come from another distribution. The same adapters, merged and evaluated with vLLM
exactly as run_pipeline.py and run_brier_bounds.py do.

Writes heldout_results.json next to every quantized_b_*/final_results.json: risk, its standard
error and a 95% Clopper-Pearson interval, for the 0-1 loss and (one-token judges) the Brier score.
"""

import argparse
import glob
import json
import os
import tempfile

import numpy as np
from scipy.stats import beta as beta_dist
from transformers import set_seed
from vllm import SamplingParams

from adapters.build import load_adapter
from preference.subsample import heldout_indices
from utils.brier import brier_losses
from utils.data import MAX_MODEL_LEN, load_splits
from utils.inference import merge_and_save, run_vllm
from utils.models import is_nemotron_model, load_tokenizer
from utils.prompts import judge_prompts, parse_output


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta_dist.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - a, k + 1, n - k))
    return lo, hi


def summarise(losses) -> dict:
    x = np.asarray(losses, dtype=np.float64)
    return {"risk": float(x.mean()), "stderr": float(x.std(ddof=1) / np.sqrt(len(x))), "n": len(x)}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--logprobs_top_k", type=int, default=20)
    args = p.parse_args()

    paths = sorted(glob.glob(os.path.join(args.run_dir, "quantized_b_*", "final_results.json")))
    if not paths:
        raise SystemExit(f"No quantized_b_*/final_results.json under {args.run_dir}")
    with open(paths[0]) as f:
        cfg = json.load(f)["config"]
    if not cfg.get("n_train"):
        raise SystemExit("This run used the whole pool (no --n_train): nothing is held out.")
    base_model, dataset_name = cfg["base_model"], cfg["dataset_name"]
    set_seed(cfg["seed"])

    pool, _ = load_splits(dataset_name)
    idx = heldout_indices(len(pool), cfg["n_train"], cfg.get("subsample_seed", 0))
    prompts, labels = judge_prompts(pool.select(idx), base_model, dataset_name)
    print(f"[heldout] {len(prompts)} pool examples outside the n = {cfg['n_train']} subsample")
    brier = not is_nemotron_model(base_model)
    tokenizer = load_tokenizer(base_model, fix_mistral_regex=True) if brier else None
    # one pass gives both: the generated verdict (0-1) and the first token's logprobs (Brier)
    sampling = SamplingParams(max_tokens=20, temperature=0.0,
                              logprobs=args.logprobs_top_k if brier else None)

    for path in paths:
        with open(path) as f:
            results = json.load(f)
        bits = results["config"]["current_quant_bits"]
        restored = os.path.join(os.path.dirname(path), f"quantized_adapter_{bits}bit",
                                "lora_adapter_restored")
        model = load_adapter(base_model, restored, cfg["seed"])
        with tempfile.TemporaryDirectory(prefix="merged_") as tmp:
            merged = merge_and_save(model, base_model, tmp)
            del model
            outputs = run_vllm(merged, prompts, MAX_MODEL_LEN[dataset_name], sampling)
        zero_one = [float(parse_output(o.text, dataset_name) != y) for o, y in zip(outputs, labels)]
        k = int(sum(zero_one))
        out = {
            "config": results["config"],
            "n_train": cfg["n_train"],
            "zero_one": {**summarise(zero_one), "ci95": clopper_pearson(k, len(zero_one))},
            "certificate_catoni": results["pac_bayes"]["bounds"]["Catoni"],
            "train_risk": results["pac_bayes"]["empirical_risk"],
            "test_risk": results.get("test_risk"),
        }
        out["certificate_holds"] = out["zero_one"]["risk"] <= out["certificate_catoni"]
        if brier:
            b, n_oov = brier_losses(outputs, labels, tokenizer)
            out["brier"] = {**summarise(b), "n_first_token_not_verdict": n_oov}
        with open(os.path.join(os.path.dirname(path), "heldout_results.json"), "w") as f:
            json.dump(out, f, indent=4)
        z = out["zero_one"]
        print(f"[{bits}-bit] held-out 0-1 risk {z['risk']:.4f} (95% CI {z['ci95'][0]:.4f}-"
              f"{z['ci95'][1]:.4f}) | train {out['train_risk']:.4f} | test {out['test_risk']:.4f} | "
              f"certificate {out['certificate_catoni']:.4f}")


if __name__ == "__main__":
    main()
