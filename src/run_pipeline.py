"""Fine-tune an adapter on a safety judge, quantise it, and certify it with a PAC-Bayes bound.

    uv run python src/run_pipeline.py --base_model meta-llama/Llama-Guard-3-1B \\
        --dataset_name HPAI-BSC/Egida --adapter_type tiny_lora --rank 2 --svd_rank 4 \\
        --weight_tying --global_scale
"""

import argparse
import gc
import json
import os
import tempfile

import numpy as np
import torch
from transformers import set_seed

from adapters.build import load_adapter
from bounds import hypothesis_bits, pac_bayes_bounds, validation_bounds
from preference.subsample import subsample_pool
from quantisation import SCALE_SEARCH_MAX_BITS, quantise
from training import max_token_length, train_model
from utils.data import DATASETS, MAX_MODEL_LEN, load_splits, train_val_split
from utils.inference import merge_and_save, zero_one_losses
from utils.prompts import by_split, eval_prompts


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--base_model", default="meta-llama/Llama-Guard-3-1B")
    p.add_argument("--dataset_name", default="HPAI-BSC/Egida", choices=DATASETS)
    p.add_argument(
        "--adapter_type", default="tiny_lora", choices=["lora", "lora_xs", "tiny_lora"]
    )
    p.add_argument(
        "--rank", type=int, default=2, help="LoRA / LoRA-XS rank r, or TinyLoRA's u."
    )
    p.add_argument(
        "--svd_rank",
        type=int,
        default=4,
        help="TinyLoRA: rank r of the frozen SVD frame.",
    )
    p.add_argument(
        "--weight_tying", action="store_true", help="TinyLoRA: one v per layer."
    )
    p.add_argument(
        "--global_scale",
        action="store_true",
        help="Tied TinyLoRA: one quantisation scale for the whole adapter (LoRA-GT).",
    )
    p.add_argument("--quant_bits", default="2,3,4", help="Comma-separated, each 2-8.")
    p.add_argument("--train_epochs", type=int, default=6)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument(
        "--val_split_fraction",
        type=float,
        default=0.0,
        help="Hold out this share of the training data and also report validation bounds.",
    )
    p.add_argument(
        "--beta", type=float, default=0.05, help="Bound failure probability."
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--n_train",
        type=int,
        default=None,
        help="[preference] Use a fixed random subset of this size as the training pool S.",
    )
    p.add_argument("--subsample_seed", type=int, default=0)
    p.add_argument("--output_root", default="./experiments")
    args = p.parse_args()
    args.quant_bits = [int(b) for b in args.quant_bits.split(",")]
    if not all(2 <= b <= 8 for b in args.quant_bits):
        p.error("--quant_bits must each be between 2 and 8")
    if args.seed < 1:
        p.error("--seed must be positive (it is Elias-coded into the hypothesis)")
    if args.weight_tying and args.adapter_type != "tiny_lora":
        p.error("--weight_tying needs --adapter_type tiny_lora")
    if args.global_scale and not args.weight_tying:
        p.error("--global_scale needs --adapter_type tiny_lora --weight_tying")
    return args


def run_name(args, n_train: int) -> str:
    if args.adapter_type == "tiny_lora":
        name = f"tinylora_u{args.rank}_svdr{args.svd_rank}{'_tied' if args.weight_tying else ''}"
    else:
        name = f"{args.adapter_type.replace('_', '')}_r{args.rank}"
    vf = f"_vf{args.val_split_fraction}" if args.val_split_fraction > 0 else ""
    ss = f"_ss{args.subsample_seed}" if args.n_train and args.subsample_seed else ""
    return f"{name}_n_{n_train}{vf}{ss}_s_{args.seed}"


def scale_tag(args, bits: int) -> str:
    if not args.global_scale:
        return "tensor"
    return "global_ss" if bits <= SCALE_SEARCH_MAX_BITS else "global"


def evaluate(model, args, prompts, labels):
    """Merge the adapter, run the judge once over all prompts and return its 0-1 losses."""
    with tempfile.TemporaryDirectory(prefix="merged_") as tmp:
        path = merge_and_save(model, args.base_model, tmp)
        return zero_one_losses(
            path, prompts, labels, MAX_MODEL_LEN[args.dataset_name], args.dataset_name
        )


def main():
    args = parse_args()
    set_seed(args.seed)

    pool, test = load_splits(args.dataset_name)
    pool = subsample_pool(pool, args.n_train, args.subsample_seed)
    train, val = train_val_split(pool, args.val_split_fraction, args.seed)
    run_dir = os.path.join(
        args.output_root,
        args.dataset_name.split("/")[-1],
        args.base_model.split("/")[-1],
        run_name(args, len(pool)),
    )
    print(
        f"[data] train {len(train)}, val {len(val or [])}, test {len(test)} -> {run_dir}"
    )

    max_length = max_token_length(train, args.base_model, args.dataset_name)
    adapter_dir = os.path.join(run_dir, "base_lora", "lora_adapter")
    trained = None
    if os.path.exists(os.path.join(adapter_dir, "adapter_model.safetensors")):
        print(f"[train] using cached adapter {adapter_dir}")
    else:
        trained, adapter_dir = train_model(
            args.base_model,
            args.dataset_name,
            train,
            os.path.join(run_dir, "base_lora"),
            args.adapter_type,
            args.rank,
            args.svd_rank,
            args.weight_tying,
            args.train_epochs,
            args.learning_rate,
            args.weight_decay,
            args.batch_size,
            max_length,
            args.seed,
        )

    # The bound is on the whole training pool, held-out validation share included.
    prompts, labels, sizes = eval_prompts(
        pool, test, val, args.base_model, args.dataset_name
    )

    result_paths = []
    for bits in args.quant_bits:
        qdir = os.path.join(run_dir, f"quantized_b_{bits}_gs_{scale_tag(args, bits)}")
        results_path = os.path.join(qdir, "final_results.json")
        cert_dir = os.path.join(qdir, f"quantized_adapter_{bits}bit")
        restored = os.path.join(cert_dir, "lora_adapter_restored")
        if os.path.exists(results_path) and os.path.exists(
            os.path.join(restored, "adapter_config.json")
        ):
            with open(results_path) as f:
                details = json.load(f)["compression_details"]
            model = load_adapter(args.base_model, restored, args.seed, "auto")
        else:
            model = trained or load_adapter(
                args.base_model, adapter_dir, args.seed, "auto"
            )
            trained = None
            restored, details = quantise(
                model,
                args.base_model,
                args.dataset_name,
                train,
                args.adapter_type,
                bits,
                cert_dir,
                args.weight_tying,
                args.global_scale,
                args.batch_size,
                max_length,
                args.seed,
            )

        losses = by_split(evaluate(model, args, prompts, labels), sizes)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        h_bits = hypothesis_bits(details, args.seed)
        results = {
            "config": {**vars(args), "current_quant_bits": bits},
            "compression_details": details,
            "pac_bayes": pac_bayes_bounds(losses["pool"], h_bits, args.beta),
            "test_risk": float(np.mean(losses["test"])),
            "n_test": sizes["test"],
        }
        if val:
            results["validation_bounds"] = validation_bounds(losses["val"], args.beta)
        os.makedirs(qdir, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(results, f, indent=4)
        result_paths.append(results_path)
        pb = results["pac_bayes"]
        print(
            f"[{bits}-bit] |h| = {h_bits} bits | train risk {pb['empirical_risk']:.4f} | "
            f"test risk {results['test_risk']:.4f} | Catoni bound (beta={args.beta}) "
            f"{pb['bounds']['Catoni']:.4f}"
        )

    # Risk before quantisation, for the distortion analysis.
    model = load_adapter(args.base_model, adapter_dir, args.seed)
    losses = by_split(evaluate(model, args, prompts, labels), sizes)
    unquantised = {
        "train_risk": float(np.mean(losses["pool"])),
        "test_risk": float(np.mean(losses["test"])),
    }
    print(
        f"[unquantised] train risk {unquantised['train_risk']:.4f} | test risk {unquantised['test_risk']:.4f}"
    )
    for path in result_paths:
        with open(path) as f:
            results = json.load(f)
        results["unquantised"] = unquantised
        with open(path, "w") as f:
            json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
