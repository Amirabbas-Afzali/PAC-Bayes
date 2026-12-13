"""Zero-shot baseline: risk of the judge without an adapter on the training pool and test set.

uv run python src/eval_baseline.py --base_model meta-llama/Llama-Guard-3-1B --dataset_name HPAI-BSC/Egida
"""

import argparse
import json
import os

import numpy as np

from bounds import validation_bounds
from utils.data import DATASETS, MAX_MODEL_LEN, load_splits, train_val_split
from utils.inference import zero_one_losses
from utils.prompts import by_split, eval_prompts


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--base_model", required=True)
    p.add_argument("--dataset_name", required=True, choices=DATASETS)
    p.add_argument(
        "--val_split_fraction",
        type=float,
        default=0.0,
        help="Also report validation bounds on this held-out share, as run_pipeline.py does.",
    )
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output_root", default="./experiments")
    args = p.parse_args()

    pool, test = load_splits(args.dataset_name)
    _, val = train_val_split(pool, args.val_split_fraction, args.seed)
    prompts, labels, sizes = eval_prompts(
        pool, test, val, args.base_model, args.dataset_name
    )
    losses = zero_one_losses(
        args.base_model,
        prompts,
        labels,
        MAX_MODEL_LEN[args.dataset_name],
        args.dataset_name,
    )

    results, split = {"config": vars(args)}, by_split(losses, sizes)
    for name, split_losses in split.items():
        results[name] = {"n": len(split_losses), "risk": float(np.mean(split_losses))}
        print(
            f"[baseline] {name}: risk {results[name]['risk']:.4f} (n={len(split_losses)})"
        )
    if val:
        results["validation_bounds"] = validation_bounds(split["val"], args.beta)
    out_dir = os.path.join(
        args.output_root,
        args.dataset_name.split("/")[-1],
        args.base_model.split("/")[-1],
        "baseline",
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "baseline_results.json"), "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
