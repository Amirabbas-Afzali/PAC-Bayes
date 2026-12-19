"""Feasibility: project a trained large adapter (LoRA, VeRA) onto pi_ref's LoRA-XS frames.

Each adapted module's update Delta W (PEFT's get_delta_weight: B A for LoRA, Lambda_b B Lambda_d A
for VeRA) is projected in closed form onto the LoRA-XS frame of rank r built from pi_ref's own
weights (Delta W_xs = s B_xs R A_xs with B_xs, A_xs fixed SVD factors): R = B_xs^+ Delta W A_xs^+ / s,
the least-squares fit in Frobenius norm. No data, no training. The result is a LoRA-XS adapter,
which the behavioural code certifies as it stands; this script only measures whether the projection
keeps the behaviour: training and held-out error of each projection, the share of ||Delta W||_F^2
kept, and the trained adapter's own errors for reference.

    python src/frame_projection.py --traj_dir <run> [<run> ...] --ranks 8,16,32
Writes <run>/projection.json and <run>/projected_loraxs_r<r>.npz (w of the projected adapter).
"""

import argparse
import json
import os

import numpy as np
import torch
from transformers import set_seed

import project_certify as pc
from preference.coords import adapter_units, get_w, set_w
from select_certify import final_w


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", nargs="+", required=True)
    p.add_argument("--ranks", default="8,16,32")
    p.add_argument("--max_heldout", type=int, default=2000)
    p.add_argument("--n_kl", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    return p.parse_args()


def module_key(name: str) -> str:
    """Module path without the PEFT wrapper prefix, shared by any adapter of the same base model."""
    return name.split("model.layers.", 1)[-1] if "model.layers." in name else name


@torch.no_grad()
def deltas(model) -> dict:
    """Delta W of every adapted linear module (float32, on CPU), keyed by module path."""
    out = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "get_delta_weight") and hasattr(mod, "base_layer"):
            out[module_key(name)] = mod.get_delta_weight("default").float().cpu()
    return out


@torch.no_grad()
def project_onto_frame(dW: dict, model_xs) -> dict:
    """Set each LoRA-XS latent map R to the least-squares fit of the module's Delta W; returns the
    share of sum ||Delta W||_F^2 the frame keeps, and per-module counts."""
    kept = total = 0.0
    seen = 0
    for name, mod in model_xs.named_modules():
        if not hasattr(mod, "default_lora_latent_mapping"):
            continue
        key = module_key(name)
        if key not in dW:
            raise SystemExit(f"module {key} not adapted by the source adapter")
        D = dW[key].double()
        B = mod.lora_B["default"].weight.detach().double().cpu()   # out x r
        A = mod.lora_A["default"].weight.detach().double().cpu()   # r x in
        s = float(mod.scaling["default"])
        R = torch.linalg.pinv(B) @ D @ torch.linalg.pinv(A) / s
        mod.default_lora_latent_mapping.weight.copy_(R.to(mod.default_lora_latent_mapping.weight))
        P = s * (B @ R @ A)
        kept += float((P * P).sum())
        total += float((D * D).sum())
        seen += 1
    if seen != len(dW):
        raise SystemExit(f"frame has {seen} modules, the source adapter {len(dW)}")
    return {"frob_share": kept / max(total, 1e-300), "modules": seen}


def main():
    args = parse_args()
    ranks = [int(r) for r in args.ranks.split(",")]
    for d in args.traj_dir:
        with open(os.path.join(d, "trajectory.json")) as f:
            cfg = json.load(f)["config"]
        set_seed(cfg["seed"])
        _, w = final_w(d)
        src = pc.build_judge_model(cfg).to(torch.float32).eval()
        units = adapter_units(src, cfg["weight_tying"])
        pc.check_origin(units, cfg)
        set_w(units, torch.tensor(w))
        dW = deltas(src)
        del src
        out = {"traj_dir": d, "source": {k: cfg[k] for k in ("adapter_type", "rank", "seed", "n_train")},
               "projections": {}}
        pres = os.path.join(d, "preserve_damped.json")
        if os.path.exists(pres):
            with open(pres) as f:
                out["trained"] = json.load(f)["deployed"]
        for r in ranks:
            xs_cfg = {**cfg, "adapter_type": "lora_xs", "rank": r, "weight_tying": False,
                      "origin_fp": None}
            model_xs = pc.build_judge_model(xs_cfg).to(torch.float32).eval()
            stats = project_onto_frame(dW, model_xs)
            w_xs = get_w(adapter_units(model_xs, False)).numpy()
            del model_xs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            evaluate, n_s, n_h = pc.setup_evaluation(xs_cfg, len(w_xs), args.max_heldout, args.n_kl,
                                                    args.batch_size)
            emp, held, kl = evaluate(w_xs)
            np.savez(os.path.join(d, f"projected_loraxs_r{r}.npz"), w=w_xs)
            out["projections"][str(r)] = {**stats, "u": len(w_xs), "train_risk": emp,
                                          "heldout_risk": held, "kl_true": kl}
            t = out.get("trained", {})
            print(f"[{os.path.basename(d)} -> LoRA-XS r = {r}] kept {stats['frob_share']:.3f} of "
                  f"||dW||^2 | train {emp:.3f} (trained {t.get('train_risk', float('nan')):.3f}) "
                  f"held-out {held:.3f} (trained {t.get('heldout_risk', float('nan')):.3f})", flush=True)
            del evaluate
        with open(os.path.join(d, "projection.json"), "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
