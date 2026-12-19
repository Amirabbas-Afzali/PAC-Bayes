"""Pilot: how much of a trained adapter's effect do N calibration prompts capture?

The behavioural code sees only the span of the calibration prompts' verdict gradients at pi_ref
(rank <= N). For a trained adapter w, project it onto the span of the first N calibration prompts'
gradients, P_N w, and compare the linearised verdict log-odds change it predicts with the full one,
l0 + G w, on two sets of prompts (gradients at pi_ref throughout):
  unseen   prompts that are neither calibration nor training prompts (new data);
  train    the adapter's own training prompts (a subsample of S).
Reported per N: R^2-type capture 1 - |G (w - P_N w)|^2 / |G w|^2, and the linearised error rate of
pi_ref, of w and of P_N w (with labels). If unseen capture saturates at small N while train capture
does not, what the calibration span misses is S-specific (memorisation), not behaviour that transfers.

Calibration and unseen prompts come from the dataset's test split (BeaverTails: 330k_test, never used
by the sweep, which reports on a held-back part of the training pool). One Gram matrix of all
gradients (stored as float16 with a per-row scale) gives every projection.

  python src/calibration_capture.py --base_model meta-llama/Llama-Guard-3-1B \
      --dataset_name PKU-Alignment/BeaverTails --adapter_type lora --rank 1 --seed 1 \
      --runs <traj dir> [<traj dir> ...] --Ns 250,500,1000,2000,4000,8000
Writes <output_root>/<dataset>/<model>/capture/<adapter tag>_s_<seed>.json.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import set_seed

import project_certify as pc
from adapters.build import adapter_tag, build_adapter
from preference.coords import adapter_units, dim, set_w
from preference.fisher import per_example_gradients, verdict_token_ids
from select_certify import final_w

TEST_SPLIT = {"PKU-Alignment/BeaverTails": "330k_test"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", required=True)
    p.add_argument("--dataset_name", default="PKU-Alignment/BeaverTails")
    p.add_argument("--adapter_type", required=True, choices=["lora_xs", "tiny_lora", "lora", "vera"])
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--svd_rank", type=int, default=4)
    p.add_argument("--weight_tying", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--runs", nargs="+", required=True, help="Trajectory dirs of this frame.")
    p.add_argument("--Ns", default="250,500,1000,2000,4000,8000,16000")
    p.add_argument("--n_unseen", type=int, default=1000)
    p.add_argument("--max_train", type=int, default=4000, help="Training prompts per run (subsample).")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_batch_tokens", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=256, help="Prompts per gradient chunk.")
    p.add_argument("--output_root", default="experiments")
    return p.parse_args()


class Rows:
    """Gradients as float16 rows with a per-row scale (the dynamic range of raw gradients is too
    wide for float16), plus each row's log-odds at pi_ref and label."""

    def __init__(self):
        self.g, self.scale, self.l0, self.safe, self.part = [], [], [], [], []

    def add(self, G, l0, safe, part):
        s = np.abs(G).max(axis=1)
        s[s == 0] = 1.0
        self.g.append((G / s[:, None]).astype(np.float16))
        self.scale.append(s)
        self.l0.append(l0)
        self.safe.append(np.asarray(safe, bool))
        self.part += [part] * len(G)

    def stack(self):
        return (np.concatenate(self.g), np.concatenate(self.scale), np.concatenate(self.l0),
                np.concatenate(self.safe), np.array(self.part))


def gradients(model, units, tok, prompts, safe, part, rows: Rows, args, max_length):
    """Per-prompt verdict gradients at pi_ref, chunk by chunk (float32 chunks, stored as float16)."""
    ids = verdict_token_ids(tok)
    order = np.argsort([len(p) for p in prompts])
    for i in range(0, len(prompts), args.chunk):
        idx = order[i:i + args.chunk]
        G, l0 = per_example_gradients(model, units, tok, [prompts[j] for j in idx], *ids,
                                      args.batch_size, max_length, add_special_tokens=True,
                                      out_dtype=np.float32, max_batch_tokens=args.max_batch_tokens)
        rows.add(G, l0, np.asarray(safe)[idx], part)
        print(f"  [{part}] {min(i + args.chunk, len(prompts))}/{len(prompts)}", flush=True)


def gram_and_moves(g16, scale, W, device, col_chunk=65536):
    """M = G G^T (all rows) and A = G W (W: u x k adapters), from the scaled float16 rows."""
    R, u = g16.shape
    M = torch.zeros((R, R), dtype=torch.float64, device=device)
    A = torch.zeros((R, W.shape[1]), dtype=torch.float64, device=device)
    for j in range(0, u, col_chunk):
        B = torch.as_tensor(g16[:, j:j + col_chunk], device=device).float()
        M += (B @ B.T).double()
        A += (B @ torch.as_tensor(W[j:j + col_chunk], device=device).float()).double()
    s = torch.as_tensor(scale, device=device, dtype=torch.float64)
    M = M * s[:, None] * s[None, :]
    A = A * s[:, None]
    return M.cpu().numpy(), A.cpu().numpy()


def capture(M, a, l0, safe, cal, sets, Ns, rcond=1e-10):
    """Per N: P_N w = G_N^T K_N^+ G_N w (K_N = G_N G_N^T), evaluated on each set X through
    G_X G_N^T K_N^+ (G_N w). Returns {set: {N: stats}}."""
    out = {name: {} for name in sets}
    for N in Ns:
        c = cal[:N]
        K = M[np.ix_(c, c)]
        ev, U = np.linalg.eigh((K + K.T) / 2)
        keep = ev > rcond * max(ev[-1], 1e-300)
        b = U[:, keep] @ ((U[:, keep].T @ a[c]) / ev[keep])
        for name, X in sets.items():
            full, proj = a[X], M[np.ix_(X, c)] @ b
            den = float((full ** 2).sum())
            err = lambda l: float(np.mean((l <= 0) != safe[X]))  # noqa: E731
            out[name][N] = {"capture": 1 - float(((full - proj) ** 2).sum()) / max(den, 1e-300),
                            "rank": int(keep.sum()), "err_ref": err(l0[X]),
                            "err_w": err(l0[X] + full), "err_proj": err(l0[X] + proj),
                            "flips_w": float(np.mean((l0[X] + full > 0) != (l0[X] > 0))),
                            "flips_kept": float(np.mean(((l0[X] + proj > 0) == (l0[X] + full > 0))
                                                        [(l0[X] + full > 0) != (l0[X] > 0)]))
                            if np.any((l0[X] + full > 0) != (l0[X] > 0)) else float("nan")}
    return out


def main():
    args = parse_args()
    set_seed(args.seed)
    Ns = sorted(int(n) for n in args.Ns.split(","))
    tag = adapter_tag(args.adapter_type, args.rank, args.svd_rank, args.weight_tying)
    out_dir = os.path.join(args.output_root, args.dataset_name.split("/")[-1],
                           args.base_model.split("/")[-1], "capture")
    os.makedirs(out_dir, exist_ok=True)
    max_length = pc.MAX_MODEL_LEN[args.dataset_name]
    tok = pc.load_tokenizer(args.base_model, fix_mistral_regex=True)

    lora_rank = args.svd_rank if args.adapter_type == "tiny_lora" else args.rank
    u_arg = args.rank if args.adapter_type == "tiny_lora" else None
    model = build_adapter(args.base_model, args.adapter_type, lora_rank, lora_rank, args.seed,
                          u_arg, args.weight_tying).to(torch.float32).eval()
    units = adapter_units(model, args.weight_tying)
    set_w(units, torch.zeros(dim(units)))  # gradients at pi_ref
    u = dim(units)
    Ns = [N for N in Ns if N <= (16000 if u <= 16384 else 8000)]  # memory: u x N float16

    # calibration + unseen prompts: the test split, never used by the sweep
    test = load_dataset(args.dataset_name, split=TEST_SPLIT[args.dataset_name])
    pick = np.random.default_rng(2027).permutation(len(test))[:max(Ns) + args.n_unseen]
    p_t, y_t = pc.judge_prompts(test.select(sorted(pick.tolist())), args.base_model, args.dataset_name)
    p_t, y_t = list(p_t), np.array(list(y_t), bool)
    perm = np.random.default_rng(0).permutation(len(p_t))
    rows, t0 = Rows(), time.time()
    gradients(model, units, tok, [p_t[i] for i in perm[:max(Ns)]], y_t[perm[:max(Ns)]], "cal",
              rows, args, max_length)
    gradients(model, units, tok, [p_t[i] for i in perm[max(Ns):]], y_t[perm[max(Ns):]], "unseen",
              rows, args, max_length)

    # each run's own training prompts (a subsample of S) and its trained adapter
    W, labels = [], []
    from select_certify import training_set

    for d in args.runs:
        with open(os.path.join(d, "trajectory.json")) as f:
            cfg = json.load(f)["config"]
        for k in ("base_model", "adapter_type", "rank", "seed"):
            if cfg[k] != getattr(args, k):
                raise SystemExit(f"{d}: {k} = {cfg[k]}, not {getattr(args, k)}")
        p_s, y_s = training_set(cfg)
        sub = np.random.default_rng(1).permutation(len(p_s))[:args.max_train]
        name = f"train:{os.path.basename(d)}"
        gradients(model, units, tok, [p_s[i] for i in sub], y_s[sub], name, rows, args, max_length)
        W.append(final_w(d)[1])
        labels.append(name)
    t_grad = time.time() - t0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    g16, scale, l0, safe, part = rows.stack()
    del rows
    device = "cuda" if torch.cuda.is_available() else "cpu"
    M, A = gram_and_moves(g16, scale, np.stack(W, 1), device)
    cal = np.flatnonzero(part == "cal")
    results = {}
    for k, name in enumerate(labels):
        sets = {"unseen": np.flatnonzero(part == "unseen"), "train": np.flatnonzero(part == name)}
        results[name.split(":", 1)[1]] = capture(M, A[:, k], l0, safe, cal, sets, Ns)
        for N in Ns:
            un, tr = results[name.split(":", 1)[1]]["unseen"][N], results[name.split(":", 1)[1]]["train"][N]
            print(f"[{name}] N {N:>6} rank {un['rank']:>6} | unseen capture {un['capture']:.3f} err "
                  f"proj {un['err_proj']:.3f} (w {un['err_w']:.3f}) | train capture {tr['capture']:.3f} "
                  f"err proj {tr['err_proj']:.3f} (w {tr['err_w']:.3f}, ref {tr['err_ref']:.3f})")
    path = os.path.join(out_dir, f"{tag}_s_{args.seed}.json")
    with open(path, "w") as f:
        json.dump({"config": vars(args), "u": u, "Ns": Ns, "seconds_gradients": t_grad,
                   "results": results}, f, indent=1)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
