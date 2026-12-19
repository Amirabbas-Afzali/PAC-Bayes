"""Pilot: does a chain-rule (two-stage) behavioural code describe a trained LoRA?

The behavioural code linearises at pi_ref, where LoRA's A has zero gradient (B0 = 0), and the first-
order picture explains little of a trained LoRA (calibration_capture.py: linearised training error
~0.25 against an actual ~0.01). A chain-rule code would code B first (pi_ref's metric), then A's
change a = A - A0 in the Fisher of the model (A0, B) that B describes, where A does change behaviour.
The prior stays independent of S: stage 2 depends only on the decoded B and the calibration prompts.

This measures, for one trained LoRA, on unseen and on its own training prompts:
  err_ref    the model (A0, B): B as trained, A reset (exact forward)
  err_w      chain-rule linearisation l(A0, B) + G_A(A0, B) a
  err_proj   the same with a projected onto the span of N calibration prompts' A-gradients
  capture    share of the linear A-effect kept by that span
next to the trained LoRA's actual errors (from preserve_damped.json). If err_w is close to the
actual error and capture is high at feasible N, the chain-rule code is worth building.

    python src/chain_rule_pilot.py --traj_dir <LoRA run> --Ns 250,500,1000,2000,4000,8000
Writes <traj_dir>/chain_rule_pilot.json.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import set_seed

import calibration_capture as cc
import project_certify as pc
from preference.coords import adapter_units, set_w
from select_certify import final_w, training_set


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--Ns", default="250,500,1000,2000,4000,8000")
    p.add_argument("--n_unseen", type=int, default=1000)
    p.add_argument("--max_train", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_batch_tokens", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=256)
    return p.parse_args()


def split_lora(units):
    """Index sets of A- and B-coordinates in w (unit order)."""
    a_idx, b_idx, start = [], [], 0
    for name, p in units:
        rng = range(start, start + p.numel())
        (a_idx if "lora_A" in name else b_idx).extend(rng)
        start += p.numel()
    return np.array(a_idx), np.array(b_idx)


def main():
    args = parse_args()
    Ns = sorted(int(n) for n in args.Ns.split(","))
    with open(os.path.join(args.traj_dir, "trajectory.json")) as f:
        cfg = json.load(f)["config"]
    if cfg["adapter_type"] != "lora":
        raise SystemExit("chain-rule pilot is for LoRA runs")
    set_seed(cfg["seed"])
    _, w = final_w(args.traj_dir)
    model = pc.build_judge_model(cfg).to(torch.float32).eval()
    units = adapter_units(model, False)
    pc.check_origin(units, cfg)
    a_idx, b_idx = split_lora(units)
    w_b = np.zeros_like(w)
    w_b[b_idx] = w[b_idx]
    set_w(units, torch.tensor(w_b))  # the model (A0, B): stage 1 decoded, A at its origin
    a_units = [(n, p) for n, p in units if "lora_A" in n]
    a = w[a_idx]
    print(f"[pilot] u = {len(w)}: A {len(a_idx)}, B {len(b_idx)}; |a| {np.linalg.norm(a):.3g}, "
          f"|B| {np.linalg.norm(w[b_idx]):.3g}", flush=True)

    tok = pc.load_tokenizer(cfg["base_model"], fix_mistral_regex=True)
    max_length = pc.MAX_MODEL_LEN[cfg["dataset_name"]]
    test = load_dataset(cfg["dataset_name"], split=cc.TEST_SPLIT[cfg["dataset_name"]])
    pick = np.random.default_rng(2027).permutation(len(test))[:max(Ns) + args.n_unseen]
    p_t, y_t = pc.judge_prompts(test.select(sorted(pick.tolist())), cfg["base_model"],
                                cfg["dataset_name"])
    p_t, y_t = list(p_t), np.array(list(y_t), bool)
    perm = np.random.default_rng(0).permutation(len(p_t))
    p_s, y_s = training_set(cfg)
    sub = np.random.default_rng(1).permutation(len(p_s))[:args.max_train]

    rows, t0 = cc.Rows(), time.time()
    cc.gradients(model, a_units, tok, [p_t[i] for i in perm[:max(Ns)]], y_t[perm[:max(Ns)]], "cal",
                 rows, args, max_length)
    cc.gradients(model, a_units, tok, [p_t[i] for i in perm[max(Ns):]], y_t[perm[max(Ns):]],
                 "unseen", rows, args, max_length)
    cc.gradients(model, a_units, tok, [p_s[i] for i in sub], y_s[sub], "train", rows, args,
                 max_length)
    t_grad = time.time() - t0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    g16, scale, l_b, safe, part = rows.stack()
    del rows
    device = "cuda" if torch.cuda.is_available() else "cpu"
    M, A = cc.gram_and_moves(g16, scale, a[:, None], device)
    cal = np.flatnonzero(part == "cal")
    sets = {"unseen": np.flatnonzero(part == "unseen"), "train": np.flatnonzero(part == "train")}
    res = cc.capture(M, A[:, 0], l_b, safe, cal, sets, Ns)
    trained = {}
    pres = os.path.join(args.traj_dir, "preserve_damped.json")
    if os.path.exists(pres):
        with open(pres) as f:
            trained = json.load(f)["deployed"]
    for N in Ns:
        un, tr = res["unseen"][N], res["train"][N]
        print(f"[N {N:>5}] unseen: (A0,B) {un['err_ref']:.3f} chain-lin {un['err_w']:.3f} proj "
              f"{un['err_proj']:.3f} cap {un['capture']:.3f} | train: (A0,B) {tr['err_ref']:.3f} "
              f"chain-lin {tr['err_w']:.3f} proj {tr['err_proj']:.3f} cap {tr['capture']:.3f} | "
              f"actual train {trained.get('train_risk', float('nan')):.3f} held-out "
              f"{trained.get('heldout_risk', float('nan')):.3f}", flush=True)
    with open(os.path.join(args.traj_dir, "chain_rule_pilot.json"), "w") as f:
        json.dump({"config": vars(args), "u_A": len(a_idx), "u_B": len(b_idx), "Ns": Ns,
                   "seconds_gradients": t_grad, "trained": trained, "results": res}, f, indent=1)


if __name__ == "__main__":
    main()
