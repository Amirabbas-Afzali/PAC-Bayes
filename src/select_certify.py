"""Certify one trained adapter with the behavioural code, choosing the menu entry by prediction.

    uv run python src/select_certify.py \\
        --traj_dir experiments/<dataset>/<model>/trajectory/loraxs_r2_n_8000_e6_s_1

white_certify.py --v2 measures the training error of every menu entry (metric power x resolution,
99 roundings of the same adapter): one pass over S each. Here the training error of every rounding is
predicted instead, from one gradient pass at the trained adapter w:

    l_i(w_hat) ~ l_i(w) + g_i^T (w_hat - w),     g_i = grad_w l_i(w),

where l_i is example i's verdict log-odds. Rounding only nudges w, so the expansion is around the
adapter itself (not around pi_ref, where the Fisher quadratic saturates). The predicted error of each
entry gives a predicted bound; the best --exact_top entries by predicted bound are then evaluated
exactly (bfloat16 judge, the hypothesis' prediction rule) and the best of those is certified.

The certificate stays valid: the code pays ln K for the whole menu (K = 99, the same menu as
white_certify.py --v2), so any rule may pick the entry, including one that looks at S. Only the
certified adapter's training error must be exact, and it is.

Passes over S: one forward+backward (gradients), plus --exact_top forward passes (default 1).
Writes <traj_dir>/select.json (and grads_S.npz: the per-example gradients, for offline analysis).
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import set_seed

import project_certify as pc
from preference.coords import adapter_units, set_w
from preference.fisher import per_example_gradients, verdict_token_ids
from preference.occam import occam_bound
from preference.whitened import (GAMMAS, S_GRID_FINE, code_length_v2, flip_sensitivity, step_profile,
                                 white_quantise, whiten_frame)

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--gammas", default=None, help="Comma list; default 0.5,0.375,0.25.")
    p.add_argument("--s_grid", default=None, help="Comma list of resolutions; default S_GRID_FINE.")
    p.add_argument("--exact_top", type=int, default=1,
                   help="Evaluate exactly this many entries with the best predicted bounds.")
    p.add_argument("--grad_dtype", default="float32", choices=list(DTYPES))
    p.add_argument("--grad_batch_size", type=int, default=4)
    p.add_argument("--max_heldout", type=int, default=2000, help="Held-out examples (reporting only).")
    p.add_argument("--n_kl", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--save_grads", type=int, default=1)
    p.add_argument("--flip_prompts", default="none", choices=["none", "cal"],
                   help="'cal': also predict, for every rounding, the share of calibration prompts "
                        "(unlabelled, never S) whose verdict flips relative to w (pred_flip_cal), from "
                        "one more gradient pass; used by preserve_certify --taus joint.")
    p.add_argument("--out_name", default="select.json")
    p.add_argument("--kappas", default="0",
                   help="Comma list: per-direction resolution s * (sigma_bar / sigma_i)^kappa, sigma_i the "
                        "verdict-flip sensitivity on the calibration prompts at pi_ref "
                        "(preference.whitened.step_profile). 0 = common resolution (v2).")
    return p.parse_args()


def training_set(cfg: dict):
    """S's prompts and 'safe' labels, as setup_evaluation builds them."""
    pool, _ = pc.load_splits(cfg["dataset_name"])
    s_idx = pc.subsample_indices(len(pool), cfg["n_train"], cfg["subsample_seed"])
    p_s, y_s = pc.judge_prompts(pool.select(s_idx), cfg["base_model"], cfg["dataset_name"])
    return list(p_s), np.array(list(y_s), dtype=bool)


def gradients_on_S(cfg: dict, w: np.ndarray, prompts: list[str], dtype, batch_size: int):
    """(G, l): per-example gradients (n, u) and log-odds (n,) of the verdict at the adapter w."""
    lora_rank = cfg["svd_rank"] if cfg["adapter_type"] == "tiny_lora" else cfg["rank"]
    u_arg = cfg["rank"] if cfg["adapter_type"] == "tiny_lora" else None
    model = pc.build_adapter(cfg["base_model"], cfg["adapter_type"], lora_rank, lora_rank,
                             cfg["seed"], u_arg, cfg["weight_tying"])
    model = model.to(dtype).eval()
    units = adapter_units(model, cfg["weight_tying"])
    set_w(units, torch.tensor(np.asarray(w, np.float64)))
    tok = pc.load_tokenizer(cfg["base_model"], fix_mistral_regex=True)
    sorted_p, inv = pc.by_length(prompts)
    G, l = per_example_gradients(model, units, tok, sorted_p, *verdict_token_ids(tok), batch_size,
                                 max_length=pc.MAX_MODEL_LEN[cfg["dataset_name"]],
                                 add_special_tokens=True, progress=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return G[inv], l[inv]


def flip_data(traj, kappas):
    """(G_cal, l0) of pi_ref on the calibration prompts, from the Fisher file, if any kappa != 0."""
    if all(k == 0 for k in kappas):
        return None
    z = np.load(os.path.join(traj["fisher_dir"], "fisher.npz"))
    return z["G"], z["l0"]


def rounding(w, F, gamma, kappa, s, cal, cache):
    """(q, w_hat, steps) of one menu entry; cache holds the frame and sensitivity per gamma."""
    if gamma not in cache:
        Vk, root = whiten_frame(F, len(w), gamma)
        cache[gamma] = (Vk, root, flip_sensitivity(Vk, *cal) if cal is not None else None)
    Vk, root, sigma = cache[gamma]
    st = step_profile(s, sigma, root, kappa) if kappa else s
    q, _, w_hat = white_quantise(w, Vk, root, st)
    return q, w_hat, st


def predict_menu(w, F, G, l, safe, gammas, s_grid, n, seed, delta, Gc=None, lc=None, kappas=(0.0,),
                 cal=None):
    """One row per menu entry: code and predicted training error / bound (no model passes); with
    (Gc, lc) also the predicted share of calibration prompts whose verdict flips."""
    K = len(gammas) * len(kappas) * len(s_grid)
    rows, cache = [], {}
    for g, kap, s in ((g, kap, s) for g in gammas for kap in kappas for s in s_grid):
        q, w_hat, st = rounding(w, F, g, kap, s, cal, cache)
        code = code_length_v2(q, st, K, seed)
        l_pred = l + G @ (w_hat - w)
        r_pred = float(np.mean((l_pred <= 0) != safe))
        row = {"gamma": g, "kappa": kap, "s": s, "nonzero": code["nonzero"], "code": code,
               "pred_train": r_pred, "pred_bound": occam_bound(r_pred, n, code["total"], delta),
               "pred_flip_S": float(np.mean((l_pred > 0) != (l > 0))), "w_hat": w_hat}
        if Gc is not None:
            row["pred_flip_cal"] = float(np.mean(((lc + Gc @ (w_hat - w)) > 0) != (lc > 0)))
        rows.append(row)
    return rows, K


def main():
    args = parse_args()
    with open(os.path.join(args.traj_dir, "trajectory.json")) as f:
        traj = json.load(f)
    cfg = traj["config"]
    set_seed(cfg["seed"])
    F = np.load(os.path.join(traj["fisher_dir"], "fisher.npz"))["F"]
    saved = np.load(os.path.join(args.traj_dir, "w.npz"))
    i_final = int(np.argmax(saved["epoch"]))
    epoch, w = float(saved["epoch"][i_final]), np.asarray(saved["w"][i_final], np.float64)
    gammas = [float(g) for g in args.gammas.split(",")] if args.gammas else list(GAMMAS)
    s_grid = [float(s) for s in args.s_grid.split(",")] if args.s_grid else list(S_GRID_FINE)

    # 1. one gradient pass over S at the trained adapter
    t0 = time.time()
    prompts, safe = training_set(cfg)
    n = len(prompts)
    G, l = gradients_on_S(cfg, w, prompts, DTYPES[args.grad_dtype], args.grad_batch_size)
    t_grad = time.time() - t0
    r_w = float(np.mean((l <= 0) != safe))
    print(f"[gradients] n {n}, u {G.shape[1]}, {t_grad:.0f}s | training error at w "
          f"({args.grad_dtype}) {r_w:.4f}")
    if args.save_grads:
        np.savez_compressed(os.path.join(args.traj_dir, "grads_S.npz"), G=G.astype(np.float32), l=l,
                            safe=safe, epoch=epoch)

    Gc = lc = None
    if args.flip_prompts == "cal":  # unlabelled calibration prompts (never S): predicted flips
        cal = pc.load_calibration(cfg["dataset_name"], None, 0)
        p_c, _ = pc.judge_prompts(cal, cfg["base_model"], cfg["dataset_name"])
        Gc, lc = gradients_on_S(cfg, w, list(p_c), DTYPES[args.grad_dtype], args.grad_batch_size)
        print(f"[gradients] calibration prompts: {len(lc)}")

    # 2. predicted training error and bound of every menu entry (no passes)
    kappas = [float(k) for k in args.kappas.split(",")]
    rows, K = predict_menu(w, F, G, l, safe, gammas, s_grid, n, cfg["seed"], args.delta, Gc, lc,
                           kappas, flip_data(traj, kappas))
    order = sorted(range(len(rows)), key=lambda i: rows[i]["pred_bound"])
    print(f"[menu] K = {K} (ln K = {math.log(K):.2f} nats); best predicted: " + ", ".join(
        f"g {rows[i]['gamma']} s {rows[i]['s']:.4f} -> {rows[i]['pred_bound']:.3f}" for i in order[:3]))

    # 3. exact evaluation of the best predicted entries; certify the best of them
    t1 = time.time()
    evaluate, n_s, n_h = pc.setup_evaluation(cfg, len(w), args.max_heldout, args.n_kl, args.batch_size)
    assert n_s == n, (n_s, n)
    chosen = []
    for i in order[:args.exact_top]:
        r = rows[i]
        emp, held, kl = evaluate(r["w_hat"])
        bound = occam_bound(emp, n, r["code"]["total"], args.delta)
        chosen.append({"gamma": r["gamma"], "kappa": r["kappa"], "s": r["s"], "nonzero": r["nonzero"],
                       "code": r["code"], "pred_train": r["pred_train"], "pred_bound": r["pred_bound"],
                       "train_risk": emp, "heldout_risk": held, "kl_true": kl, "bound": bound})
        print(f"[exact] g {r['gamma']} s {r['s']:.4f} nnz {r['nonzero']} | train {emp:.4f} "
              f"(predicted {r['pred_train']:.4f}) held-out {held:.4f} | code {r['code']['total']:.1f} "
              f"| bound {bound:.4f} (predicted {r['pred_bound']:.4f})")
    t_exact = time.time() - t1
    cert = min(chosen, key=lambda c: c["bound"])

    out = {"config": vars(args), "traj_config": cfg, "epoch": epoch, "u": len(w), "n": n,
           "n_heldout": n_h, "menu_size": K, "gammas": gammas, "kappas": kappas, "s_grid": s_grid,
           "train_risk_at_w_linearisation": r_w,
           "seconds": {"gradients": t_grad, "exact": t_exact},
           "rows": [{k: v for k, v in r.items() if k != "w_hat"} for r in rows],
           "chosen": chosen, "certificate": cert}
    path = os.path.join(args.traj_dir, args.out_name)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[certificate] bound {cert['bound']:.4f} (train {cert['train_risk']:.4f}, held-out "
          f"{cert['heldout_risk']:.4f}) | gradients {t_grad:.0f}s, exact {t_exact:.0f}s -> {path}")


if __name__ == "__main__":
    main()
