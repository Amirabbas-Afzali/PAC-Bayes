"""Brier-score PAC-Bayes bounds for a finished run_pipeline.py run.

    uv run python src/run_brier_bounds.py --run_dir experiments/Egida/Llama-Guard-3-1B/<run>

Writes brier_results.json next to every quantized_b_*/final_results.json in the run. The judge
must answer with a single safe/unsafe token, so Nemotron (a reasoning model) is not supported.
"""

import argparse
import glob
import json
import os
import tempfile

import numpy as np
from transformers import set_seed
from vllm import SamplingParams

from adapters.build import load_adapter
from bounds import pac_bayes_bounds, validation_bounds
from preference.subsample import subsample_pool
from utils.brier import brier_losses
from utils.data import MAX_MODEL_LEN, load_splits, train_val_split
from utils.inference import merge_and_save, run_vllm
from utils.models import is_nemotron_model, load_tokenizer
from utils.prompts import by_split, eval_prompts


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--run_dir", required=True, help="A run directory of run_pipeline.py."
    )
    p.add_argument("--logprobs_top_k", type=int, default=20)
    args = p.parse_args()

    result_paths = sorted(
        glob.glob(os.path.join(args.run_dir, "quantized_b_*", "final_results.json"))
    )
    if not result_paths:
        raise SystemExit(f"No quantized_b_*/final_results.json under {args.run_dir}")
    with open(result_paths[0]) as f:
        cfg = json.load(f)["config"]
    base_model, dataset_name, seed = cfg["base_model"], cfg["dataset_name"], cfg["seed"]
    if is_nemotron_model(base_model):
        raise SystemExit("Brier bounds need a first-token safe/unsafe judge.")
    set_seed(seed)

    pool, test = load_splits(dataset_name)
    pool = subsample_pool(pool, cfg.get("n_train"), cfg.get("subsample_seed", 0))
    _, val = train_val_split(pool, cfg["val_split_fraction"], seed)
    prompts, labels, sizes = eval_prompts(pool, test, val, base_model, dataset_name)
    tokenizer = load_tokenizer(base_model, fix_mistral_regex=True)
    sampling = SamplingParams(
        max_tokens=1, temperature=0.0, logprobs=args.logprobs_top_k
    )

    for path in result_paths:
        with open(path) as f:
            results = json.load(f)
        bits = results["config"]["current_quant_bits"]
        restored = os.path.join(
            os.path.dirname(path),
            f"quantized_adapter_{bits}bit",
            "lora_adapter_restored",
        )
        model = load_adapter(base_model, restored, seed)
        with tempfile.TemporaryDirectory(prefix="merged_") as tmp:
            merged = merge_and_save(model, base_model, tmp)
            del model
            outputs = run_vllm(merged, prompts, MAX_MODEL_LEN[dataset_name], sampling)
        all_losses, n_oov = brier_losses(outputs, labels, tokenizer)
        losses = by_split(all_losses, sizes)

        h_bits = results["pac_bayes"]["hypothesis_bits"]
        out = {
            "config": results["config"],
            "pac_bayes": pac_bayes_bounds(losses["pool"], h_bits, cfg["beta"]),
            "test_brier": float(np.mean(losses["test"])),
            "n_test": sizes["test"],
            # First tokens that are neither verdict get P(safe) = 0.5.
            "n_first_token_not_verdict": n_oov,
        }
        if val:
            out["validation_bounds"] = validation_bounds(losses["val"], cfg["beta"])
        with open(os.path.join(os.path.dirname(path), "brier_results.json"), "w") as f:
            json.dump(out, f, indent=4)
        print(
            f"[{bits}-bit] train Brier {out['pac_bayes']['empirical_risk']:.4f} | "
            f"test Brier {out['test_brier']:.4f} | "
            f"Catoni bound {out['pac_bayes']['bounds']['Catoni']:.4f} | "
            f"first tokens neither safe nor unsafe: {n_oov}"
        )


if __name__ == "__main__":
    main()
