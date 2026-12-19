"""Certify trained adapters projected onto k directions: Fisher eigenvectors vs random subspaces.

    uv run python src/project_certify.py \\
        --traj_dir experiments/<dataset>/<model>/trajectory/loraxs_r4_n_1000_e30_s_1 --epochs best,final

For each chosen epoch of a divergence path (train_trajectory.py's w.npz), and each configuration of a
menu fixed in advance (kind x k x bits, see preference.projection), builds the projected, re-quantised
hypothesis w_hat, measures its 0-1 error on S (empirical) and on held-out pool examples, its true KL
to pi_ref on calibration prompts, and its certificates (kl Occam) with the menu size paid in the code.

Errors are measured with the HF model in bfloat16: the verdict is 'unsafe' iff z_unsafe > z_safe for
the first generated token (Llama Guard's first token is the verdict). That defines the hypothesis'
prediction rule, so empirical and held-out error use the same rule. For reference, the unprojected
single-scale adapter is evaluated too and compared with the trajectory's vLLM numbers ('full').

Writes <traj_dir>/projection.json, rewritten after every configuration.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import set_seed

from adapters.build import build_adapter
from preference.calibration import load_calibration
from preference.coords import adapter_units, origin_fingerprint, set_w
from preference.diagnostics import log_odds_of
from preference.fisher import mean_bernoulli_kl
from preference.projection import (KINDS, certify, code_lengths, default_ks, fisher_eig, frame,
                                   menu, project_quantise)
from preference.single_scale import certificates, quantise
from preference.subsample import heldout_indices, reserve_split, subsample_indices
from utils.data import MAX_MODEL_LEN, load_splits
from utils.models import load_tokenizer
from utils.prompts import judge_prompts


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--epochs", default="best,final",
                   help="Comma list of epoch numbers, 'best' (lowest held-out error) or 'final'.")
    p.add_argument("--ks", default=None, help="Comma list; default 4, 8, ..., u.")
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("--bits", default="4")
    p.add_argument("--random_seeds", default="0,1")
    p.add_argument("--max_heldout", type=int, default=2000)
    p.add_argument("--n_kl", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--delta", type=float, default=0.05)
    return p.parse_args()


def build_judge_model(cfg: dict):
    """The trajectory's adapter frame, rebuilt from its seed (weights = the initial adapter)."""
    lora_rank = cfg["svd_rank"] if cfg["adapter_type"] == "tiny_lora" else cfg["rank"]
    u = cfg["rank"] if cfg["adapter_type"] == "tiny_lora" else None
    return build_adapter(cfg["base_model"], cfg["adapter_type"], lora_rank, lora_rank, cfg["seed"],
                         u, cfg["weight_tying"])


def check_origin(units, cfg: dict) -> None:
    """The rebuilt frame must start where training started (w is measured from there)."""
    want, got = cfg.get("origin_fp"), origin_fingerprint(units)
    if want is None and got is None:
        return
    if want is None or got is None or not np.allclose(want, got, rtol=1e-5, atol=1e-6):
        raise SystemExit(f"rebuilt adapter origin {got} differs from training's {want}")


class Judge:
    """The adapter model in bfloat16 on one device; errors from the sign of the verdict log-odds."""

    def __init__(self, cfg: dict, batch_size: int):
        self.model = build_judge_model(cfg).to(torch.bfloat16).eval()
        self.units = adapter_units(self.model, cfg["weight_tying"])
        check_origin(self.units, cfg)
        self.u = sum(p.numel() for _, p in self.units)
        self.tok = load_tokenizer(cfg["base_model"], fix_mistral_regex=True)
        self.kw = dict(max_length=MAX_MODEL_LEN[cfg["dataset_name"]], add_special_tokens=True,
                       batch_size=batch_size)

    def log_odds(self, w, prompts_sorted):
        set_w(self.units, torch.tensor(np.asarray(w, np.float64)))
        with torch.no_grad():
            return log_odds_of(self.model, self.tok, prompts_sorted, **self.kw)


def by_length(prompts):
    """Order prompts by length (less padding); returns (sorted prompts, inverse permutation)."""
    order = np.argsort([len(p) for p in prompts], kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return [prompts[i] for i in order], inv


def reporting_heldout(cfg: dict, pool_size: int, max_heldout: int | None) -> list[int]:
    """The labelled held-out pool examples used for reporting: the reserve's first half when the
    trajectory has a reserve (n-sweep), else a seeded random subset of the pool examples not in S."""
    if cfg.get("reserve"):
        h_idx = reserve_split(pool_size, cfg["reserve"], cfg["subsample_seed"])[0]
        if max_heldout and max_heldout < len(h_idx):
            h_idx = sorted(np.random.default_rng(54321).choice(h_idx, size=max_heldout,
                                                               replace=False).tolist())
        return h_idx
    h_idx = heldout_indices(pool_size, cfg["n_train"], cfg["subsample_seed"])
    if cfg.get("max_heldout") and cfg["max_heldout"] < len(h_idx):
        rng = np.random.default_rng(12345)
        h_idx = sorted(rng.choice(h_idx, size=cfg["max_heldout"], replace=False).tolist())
    if max_heldout and max_heldout < len(h_idx):
        rng = np.random.default_rng(54321)
        h_idx = sorted(rng.choice(h_idx, size=max_heldout, replace=False).tolist())
    return h_idx


def setup_evaluation(cfg: dict, u: int, max_heldout: int, n_kl: int, batch_size: int):
    """The judge and an evaluate(w) -> (train error on S, held-out error, KL to pi_ref) function.

    S is the trajectory's training subset; held-out is a seeded random subset of the trajectory's
    held-out pool examples; KL is measured on n_kl calibration prompts.
    """
    # the same S as the trajectory; held-out: a seeded random subset of the trajectory's held-out set
    pool, test = load_splits(cfg["dataset_name"])
    s_idx = subsample_indices(len(pool), cfg["n_train"], cfg["subsample_seed"])
    p_s, y_s = judge_prompts(pool.select(s_idx), cfg["base_model"], cfg["dataset_name"])
    if cfg.get("heldout_source") == "test":  # small datasets trained on their whole pool
        h_ds = test
        if max_heldout and max_heldout < len(test):
            h_ds = test.select(sorted(np.random.default_rng(54321).choice(
                len(test), size=max_heldout, replace=False).tolist()))
        p_h, y_h = judge_prompts(h_ds, cfg["base_model"], cfg["dataset_name"])
    else:
        h_idx = reporting_heldout(cfg, len(pool), max_heldout)
        p_h, y_h = judge_prompts(pool.select(h_idx), cfg["base_model"], cfg["dataset_name"])
    cal_ds = cfg.get("cal_dataset") or cfg["dataset_name"]
    cal = load_calibration(cal_ds, n_kl, 0)
    p_c, _ = judge_prompts(cal, cfg["base_model"], cal_ds)
    prompts = p_s + p_h
    safe = np.array(list(y_s) + list(y_h), dtype=bool)
    cut = len(p_s)
    sorted_p, inv = by_length(prompts)
    sorted_c, inv_c = by_length(p_c)
    print(f"[data] S {len(p_s)} | held-out {len(p_h)} | calibration {len(p_c)}")

    judge = Judge(cfg, batch_size)
    if judge.u != u:
        raise SystemExit(f"adapter has {judge.u} coordinates, the Fisher {u}")
    l_ref = judge.log_odds(np.zeros(u), sorted_c)[inv_c]

    def evaluate(w_hat):
        l = judge.log_odds(w_hat, sorted_p)[inv]
        loss = ((l <= 0) != safe).astype(np.float64)  # predict safe iff z_unsafe <= z_safe
        l_c = judge.log_odds(w_hat, sorted_c)[inv_c]
        return float(loss[:cut].mean()), float(loss[cut:].mean()), mean_bernoulli_kl(l_ref, l_c)

    return evaluate, len(p_s), len(p_h)


def main():
    args = parse_args()
    with open(os.path.join(args.traj_dir, "trajectory.json")) as f:
        traj = json.load(f)
    cfg = traj["config"]
    set_seed(cfg["seed"])
    F = np.load(os.path.join(traj["fisher_dir"], "fisher.npz"))["F"]
    saved = np.load(os.path.join(args.traj_dir, "w.npz"))
    ws = {float(e): w for e, w in zip(saved["epoch"], saved["w"])}
    rows_t = [r for r in traj["rows"] if r["epoch"] >= 1]

    epochs = []
    for e in args.epochs.split(","):
        if e == "best":
            epochs.append(min(rows_t, key=lambda r: r["heldout_risk"])["epoch"])
        elif e == "final":
            epochs.append(max(r["epoch"] for r in rows_t))
        else:
            epochs.append(float(e))
    epochs = list(dict.fromkeys(epochs))

    u = len(F)
    ks = [int(k) for k in args.ks.split(",")] if args.ks else default_ks(u)
    bits_list = [int(b) for b in args.bits.split(",")]
    kinds = args.kinds.split(",")
    rseeds = [int(s) for s in args.random_seeds.split(",")]
    items = menu(u, ks, kinds, bits_list, rseeds)
    K = len(items)
    phi, V = fisher_eig(F)
    print(f"[menu] u {u} | ks {ks} | kinds {kinds} | bits {bits_list} | random seeds {rseeds} "
          f"| K = {K} configurations (ln K = {math.log(K):.2f} nats)")

    evaluate, n_s, n_h = setup_evaluation(cfg, u, args.max_heldout, args.n_kl, args.batch_size)

    out_path = os.path.join(args.traj_dir, "projection.json")
    result = {"config": vars(args), "traj_config": cfg, "u": u, "menu_size": K, "ks": ks,
              "epochs": epochs, "n": n_s, "n_heldout": n_h, "rows": []}
    t0 = time.time()
    emp0, held0, _ = evaluate(np.zeros(u))
    result["pi_ref"] = {"train_risk": emp0, "heldout_risk": held0}
    print(f"[pi_ref] train {emp0:.3f} held-out {held0:.3f}  ({time.time() - t0:.0f}s per evaluation)")

    for ep in epochs:
        w = ws[float(ep)]
        tr = [r for r in rows_t if r["epoch"] == ep and r["bits"] == bits_list[0]]
        # reference: the unprojected adapter on the trajectory's single-scale grid
        for bits in bits_list:
            q, c = quantise(w, bits)
            wq = c * q.astype(np.float64)
            emp, held, kl = evaluate(wq)
            cert = certificates(q, c, bits, F, emp, n_s, args.delta, cfg["seed"])
            row = {"epoch": ep, "kind": "full", "k": u, "bits": bits, "frame_seed": 0,
                   "train_risk": emp, "heldout_risk": held, "kl_true": kl,
                   "half_wFw": 0.5 * float(wq @ F @ wq), "norm2_kept": 1.0,
                   "codes": {"uniform": cert["codes"]["uniform"]["code_nats"],
                             "iso": cert["codes"]["gauss_k0"]["code_nats"],
                             "pref": cert["codes"]["gauss_k10"]["code_nats"]},
                   "bounds": {"uniform": cert["codes"]["uniform"]["bound"],
                              "iso": cert["codes"]["gauss_k0"]["bound"],
                              "pref": cert["codes"]["gauss_k10"]["bound"]},
                   "vllm_train_risk": tr[0]["train_risk"] if tr else None,
                   "vllm_heldout_risk": tr[0]["heldout_risk"] if tr else None}
            result["rows"].append(row)
            print(f"[epoch {ep:>4} full, {bits}-bit] train {emp:.3f} (vLLM {row['vllm_train_risk']}) "
                  f"held-out {held:.3f} KL {kl:.3f} | bound iso {row['bounds']['iso']:.3f}")
        for it in items:
            B, g = frame(it["kind"], it["k"], phi, V, it["frame_seed"])
            q, c, s, w_hat = project_quantise(w, B, g, it["bits"])
            emp, held, kl = evaluate(w_hat)
            codes = code_lengths(q, s, B.T @ F @ B, it["bits"], K, cfg["seed"])
            bounds = certify(emp, n_s, codes, args.delta)
            row = {"epoch": ep, **it, "train_risk": emp, "heldout_risk": held, "kl_true": kl,
                   "half_wFw": 0.5 * float(w_hat @ F @ w_hat),
                   "norm2_kept": float(np.sum((B.T @ w) ** 2) / max(float(w @ w), 1e-300)),
                   "q_nonzero": int(np.count_nonzero(q)), "scale": c, "codes": codes,
                   "bounds": bounds}
            result["rows"].append(row)
            print(f"[epoch {ep:>4} {it['kind']:<14} k {it['k']:>4} s{it['frame_seed']} {it['bits']}-bit] "
                  f"train {emp:.3f} held-out {held:.3f} KL {kl:.3f} | code iso {codes['iso']:7.1f} "
                  f"| bound iso {bounds['iso']:.3f} pref {bounds['pref']:.3f} uniform {bounds['uniform']:.3f}")
            with open(out_path, "w") as f:
                json.dump(result, f, indent=1)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[done] {len(result['rows'])} rows in {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
