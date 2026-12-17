"""Compute the reference Fisher F_hat of a judge in an adapter's coordinates, with real-scale checks.

    uv run python src/compute_fisher.py --base_model meta-llama/Llama-Guard-3-1B \\
        --dataset_name nvidia/Aegis-AI-Content-Safety-Dataset-2.0 \\
        --adapter_type tiny_lora --rank 4 --svd_rank 4 --weight_tying --checks

The adapter frame (SVD factors, projections) is rebuilt from the seed exactly as run_pipeline.py
builds it, so F_hat lives in the coordinates of the adapters that run certifies. Nothing here reads
S or any label: the prior depends only on pi_ref, the frame and the calibration prompts.

Writes to <output_root>/<dataset>/<model>/fisher/<adapter tag>_s_<seed>/:
    fisher.npz        F (u x u), G (N x u per-prompt gradients), l0 (N log-odds), cal_indices
                      (u > preference.metric.DENSE_MAX, e.g. LoRA, VeRA: no F, G in float32,
                      uncompressed; preference.metric builds the eigenvectors from G)
    fisher_meta.json  config, timing, spectrum summary and the checks
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from transformers import set_seed

from adapters.build import adapter_tag as frame_tag
from adapters.build import build_adapter
from preference.calibration import load_calibration
from preference.coords import adapter_units, origin_fingerprint
from preference.diagnostics import adapter_kl, lemma1_curve, reference_check, split_half
from preference.fisher import fisher_from_gradients, reference_fisher, spectrum_summary
from preference.hypothesis import read_certificate, weights
from preference.metric import DENSE_MAX, Metric
from utils.data import DATASETS, MAX_MODEL_LEN
from utils.models import load_tokenizer
from utils.prompts import judge_prompts

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float64": torch.float64}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", default="meta-llama/Llama-Guard-3-1B")
    p.add_argument("--dataset_name", required=True, choices=DATASETS)
    p.add_argument("--adapter_type", default="tiny_lora", choices=["lora_xs", "tiny_lora", "lora", "vera"])
    p.add_argument("--rank", type=int, default=4, help="LoRA-XS / LoRA / VeRA rank r, or TinyLoRA's u.")
    p.add_argument("--svd_rank", type=int, default=4, help="TinyLoRA: rank of the SVD frame.")
    p.add_argument("--weight_tying", action="store_true")
    p.add_argument("--seed", type=int, default=1, help="Adapter seed: must match the run's.")
    p.add_argument("--n_cal", type=int, default=None, help="Use at most this many prompts.")
    p.add_argument("--cal_seed", type=int, default=0)
    p.add_argument("--dtype", default="float32", choices=list(DTYPES))
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--add_special_tokens", type=int, default=1,
                   help="1 (default) tokenises as the HF default, as vLLM and TRL do.")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--checks", action="store_true", help="Run the real-scale checks.")
    p.add_argument("--n_check", type=int, default=64, help="Prompts used by the checks.")
    p.add_argument("--adapter_runs", nargs="*", default=[],
                   help="run_pipeline.py run dirs whose quantised adapters get a true-KL check.")
    p.add_argument("--output_root", default="./experiments")
    return p.parse_args()


def adapter_tag(args) -> str:
    return frame_tag(args.adapter_type, args.rank, args.svd_rank, args.weight_tying)


def build(args):
    lora_rank = args.svd_rank if args.adapter_type == "tiny_lora" else args.rank
    u = args.rank if args.adapter_type == "tiny_lora" else None
    model = build_adapter(args.base_model, args.adapter_type, lora_rank, lora_rank, args.seed,
                          u, args.weight_tying)
    model = model.to(DTYPES[args.dtype]).eval()
    if args.gradient_checkpointing:
        model.get_base_model().gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        # HF checkpoints only in train mode; that is safe only if nothing is stochastic
        active = [n for n, m in model.named_modules()
                  if isinstance(m, torch.nn.Dropout) and m.p > 0]
        if active:
            raise ValueError(f"dropout active in {active[:3]}...; cannot use train mode")
        model.train()
    return model


def trained_adapters(run_dir: str, args):
    """(label, w*) for each quantised TinyLoRA adapter of a run, checked against our frame."""
    out = []
    for path in sorted(glob.glob(os.path.join(run_dir, "quantized_b_*", "final_results.json"))):
        with open(path) as f:
            res = json.load(f)
        cfg, details = res["config"], res["compression_details"]
        same = (cfg["base_model"] == args.base_model and cfg["adapter_type"] == args.adapter_type
                and cfg["rank"] == args.rank and cfg["svd_rank"] == args.svd_rank
                and cfg["weight_tying"] == args.weight_tying and cfg["seed"] == args.seed)
        if not same:
            raise ValueError(f"{path} was trained in another frame than this Fisher")
        bits = cfg["current_quant_bits"]
        cert = os.path.join(os.path.dirname(path), f"quantized_adapter_{bits}bit")
        q, scales = read_certificate(cert, details)
        out.append((f"{os.path.basename(run_dir)}/b{bits}", weights(q, scales, details["num_units"])))
    return out


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = os.path.join(args.output_root, args.dataset_name.split("/")[-1],
                           args.base_model.split("/")[-1], "fisher",
                           f"{adapter_tag(args)}_s_{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    cal = load_calibration(args.dataset_name, args.n_cal, args.cal_seed)
    prompts, _ = judge_prompts(cal, args.base_model, args.dataset_name)  # labels unused
    tokenizer = load_tokenizer(args.base_model, fix_mistral_regex=True)
    kw = dict(max_length=MAX_MODEL_LEN[args.dataset_name],
              add_special_tokens=bool(args.add_special_tokens))
    print(f"[fisher] {len(prompts)} calibration prompts -> {out_dir}")

    model = build(args)
    t0 = time.time()
    F, G, l0, units = reference_fisher(model, tokenizer, prompts, args.weight_tying,
                                       args.batch_size, progress=True, dense_max=DENSE_MAX, **kw)
    seconds = time.time() - t0
    if F is not None:
        spec = spectrum_summary(F)
        eig = np.linalg.eigvalsh(F)[::-1]
        np.savez_compressed(os.path.join(out_dir, "fisher.npz"), F=F, G=G, l0=l0,
                            cal_indices=np.arange(len(G)))
    else:  # large frame: the non-zero spectrum from the N x N Gram matrix
        np.savez(os.path.join(out_dir, "fisher.npz"), G=G, l0=l0, cal_indices=np.arange(len(G)))
        met = Metric.from_gradients(G, l0)
        eig = met.phi
        tr = float(eig.sum())
        spec = {"u": met.u, "trace": tr, "mean_eig": met.mean_eig, "max_eig": float(eig[0]),
                "numerical_rank": len(eig), "effective_dim": tr ** 2 / float((eig ** 2).sum()),
                "top10_share": float(eig[:10].sum() / tr),
                "k90": int(np.searchsorted(np.cumsum(eig) / tr, 0.90) + 1),
                "k99": int(np.searchsorted(np.cumsum(eig) / tr, 0.99) + 1)}
    print(f"[fisher] u = {spec['u']}, N = {len(G)}, {seconds:.0f}s; trace {spec['trace']:.4g}, "
          f"rank {spec['numerical_rank']}, effective dim {spec['effective_dim']:.1f}, "
          f"top-10 share {spec['top10_share']:.3f}")
    meta = {"config": {**vars(args), "origin_fp": origin_fingerprint(units)},
            "n_cal": len(G), "seconds": seconds, "spectrum": spec,
            "p0_mean": float(np.mean(1 / (1 + np.exp(-l0)))), "eigenvalues": eig.tolist()}

    if args.checks and F is None:
        raise SystemExit("--checks needs a dense Fisher")
    if args.checks:
        m = min(args.n_check, len(G))
        sub = prompts[:m]
        F_sub = fisher_from_gradients(G[:m], l0[:m])
        checks = {"reference": reference_check(model, units, tokenizer, sub[:8], **kw),
                  "split_half": split_half(G, l0)}
        phi, V = np.linalg.eigh(F_sub)
        rng = np.random.default_rng(0)
        directions = {"top_eigvec": V[:, -1], "median_eigvec": V[:, len(phi) // 2],
                      "random": rng.standard_normal(len(phi))}
        checks["lemma1"] = lemma1_curve(model, units, tokenizer, sub, F_sub, l0[:m], directions, **kw)
        for run in args.adapter_runs:
            for label, w in trained_adapters(run, args):
                checks.setdefault("adapters", {})[label] = adapter_kl(
                    model, units, tokenizer, sub, l0[:m], F_sub, w, **kw)
        if args.dtype != "bfloat16" and m >= 8:
            # how much bfloat16 would have changed F on a few prompts
            model_bf = model.to(torch.bfloat16)
            units_bf = adapter_units(model_bf, args.weight_tying)
            from preference.fisher import per_example_gradients, verdict_token_ids
            G_bf, l_bf = per_example_gradients(model_bf, units_bf, tokenizer, sub[:16],
                                               *verdict_token_ids(tokenizer), **kw)
            F_bf, F_ref = fisher_from_gradients(G_bf, l_bf), fisher_from_gradients(G[:16], l0[:16])
            checks["bfloat16_rel_error"] = float(np.linalg.norm(F_bf - F_ref) / np.linalg.norm(F_ref))
        meta["checks"] = checks
        print(json.dumps(checks, indent=1)[:4000])

    with open(os.path.join(out_dir, "fisher_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
