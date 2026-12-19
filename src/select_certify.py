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

The certificate stays valid: the code pays ln K for the whole menu (metric power x damping x
resolution, fixed in advance; with --damps 0 it is white_certify.py --v2's K = 99), so any rule may
pick the entry, including one that looks at S. Only the certified adapter's training error must be
exact, and it is.

Damping (preference.metric): F + lambda I keeps directions the calibration prompts do not see at a
floor precision instead of dropping them (needed when u exceeds the Fisher's rank: LoRA-XS r = 8,
LoRA, VeRA). Every menu entry is built first; each example's gradient is then projected on the K
moves w_hat - w on the device, so the n x u gradient matrix is never stored.

Passes over S: one forward+backward (gradients), plus --exact_top forward passes (default 1).
Writes <traj_dir>/select.json.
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
from preference.metric import DAMPS, Metric, code_length_damped
from preference.occam import occam_bound
from preference.whitened import GAMMAS, S_GRID_FINE

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--gammas", default=None, help="Comma list; default 0.5,0.375,0.25.")
    p.add_argument("--damps", default=None,
                   help="Comma list of dampings c (lambda = c tr(F)/u); default preference.metric.DAMPS. "
                        "'0' is the undamped code.")
    p.add_argument("--s_grid", default=None, help="Comma list of resolutions; default S_GRID_FINE.")
    p.add_argument("--exact_top", type=int, default=1,
                   help="Evaluate exactly this many entries with the best predicted bounds.")
    p.add_argument("--grad_dtype", default="float32", choices=list(DTYPES))
    p.add_argument("--grad_batch_size", type=int, default=4)
    p.add_argument("--grad_max_tokens", type=int, default=4096,
                   help="Cap on (batch size) x (longest prompt) in the gradient pass: long prompts go "
                        "in smaller batches (eager attention memory is quadratic in length).")
    p.add_argument("--max_heldout", type=int, default=2000, help="Held-out examples (reporting only).")
    p.add_argument("--n_kl", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--save_grads", type=int, default=0, help="Unused (kept for old job scripts).")
    p.add_argument("--flip_prompts", default="none", choices=["none", "cal"],
                   help="'cal': also predict, for every rounding, the share of calibration prompts "
                        "(unlabelled, never S) whose verdict flips relative to w (pred_flip_cal), from "
                        "one more gradient pass; used by preserve_certify --taus joint.")
    p.add_argument("--out_name", default="select.json")
    p.add_argument("--fisher_dir", default=None,
                   help="Certify with this Fisher (the prior) instead of the run's own, e.g. one from "
                        "another dataset's calibration prompts for the same model, adapter and seed.")
    return p.parse_args()


def training_set(cfg: dict):
    """S's prompts and 'safe' labels, as setup_evaluation builds them."""
    pool, _ = pc.load_splits(cfg["dataset_name"])
    s_idx = pc.subsample_indices(len(pool), cfg["n_train"], cfg["subsample_seed"])
    p_s, y_s = pc.judge_prompts(pool.select(s_idx), cfg["base_model"], cfg["dataset_name"])
    return list(p_s), np.array(list(y_s), dtype=bool)


def projected_gradients(cfg: dict, w: np.ndarray, prompts: list[str], dtype, batch_size: int,
                        moves: np.ndarray, max_tokens: int | None = None):
    """(P, l): P[i, j] = g_i^T moves[:, j] with g_i = grad_w l_i(w) (never stored), and the
    log-odds l_i(w) of the verdict at the adapter w."""
    model = pc.build_judge_model(cfg)
    model = model.to(dtype).eval()
    units = adapter_units(model, cfg["weight_tying"])
    pc.check_origin(units, cfg)
    set_w(units, torch.tensor(np.asarray(w, np.float64)))
    tok = pc.load_tokenizer(cfg["base_model"], fix_mistral_regex=True)
    sorted_p, inv = pc.by_length(prompts)
    P, l = per_example_gradients(model, units, tok, sorted_p, *verdict_token_ids(tok), batch_size,
                                 max_length=pc.MAX_MODEL_LEN[cfg["dataset_name"]],
                                 add_special_tokens=True, progress=True, project=moves,
                                 max_batch_tokens=max_tokens)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return P[inv], l[inv]


def check_fisher_frame(fisher_dir: str, cfg: dict) -> None:
    """A Fisher from elsewhere must belong to the same frame: model, adapter, rank and seed (the
    calibration prompts may differ: they only shape the prior)."""
    with open(os.path.join(fisher_dir, "fisher_meta.json")) as f:
        fc = json.load(f)["config"]
    keys = ("base_model", "adapter_type", "rank", "seed")
    if any(fc.get(k) != cfg.get(k) for k in keys) or (
            cfg["adapter_type"] == "tiny_lora"
            and any(fc.get(k) != cfg.get(k) for k in ("svd_rank", "weight_tying"))):
        raise SystemExit(f"Fisher {fisher_dir} is for another frame: "
                         f"{[fc.get(k) for k in keys]} vs {[cfg.get(k) for k in keys]}")
    want, got = fc.get("origin_fp"), cfg.get("origin_fp")
    if (want is None) != (got is None) or (
            want is not None and not np.allclose(want, got, rtol=1e-5, atol=1e-6)):
        raise SystemExit(f"Fisher {fisher_dir} was computed at another origin")


def menu(gammas, damps, s_grid):
    return [(g, c, s) for g in gammas for c in damps for s in s_grid]


def rounding(w, metric: Metric, gamma, damp, s, z=None):
    """(q, q_res, w_hat) of one menu entry."""
    return metric.quantise(w, gamma, damp, s, z)


def build_menu(w, metric: Metric, entries, seed):
    """Codes of every entry and the moves w_hat - w (u x K, float32)."""
    K = len(entries)
    z = metric.project(w)
    moves = np.empty((len(w), K), np.float32)
    codes = []
    for j, (g, c, s) in enumerate(entries):
        q, q_res, w_hat = rounding(w, metric, g, c, s, z)
        codes.append(code_length_damped(q, q_res, s, K, seed))
        moves[:, j] = w_hat - w
    return codes, moves


def predict_rows(entries, codes, P, l, safe, n, delta, Pc=None, lc=None):
    """One row per menu entry: code and predicted training error / bound (no model passes); with
    (Pc, lc) also the predicted share of calibration prompts whose verdict flips."""
    rows = []
    for j, ((g, c, s), code) in enumerate(zip(entries, codes)):
        l_pred = l + P[:, j]
        r_pred = float(np.mean((l_pred <= 0) != safe))
        row = {"gamma": g, "damp": c, "s": s, "nonzero": code["nonzero"], "code": code,
               "pred_train": r_pred, "pred_bound": occam_bound(r_pred, n, code["total"], delta),
               "pred_flip_S": float(np.mean((l_pred > 0) != (l > 0)))}
        if Pc is not None:
            row["pred_flip_cal"] = float(np.mean(((lc + Pc[:, j]) > 0) != (lc > 0)))
        rows.append(row)
    return rows


def final_w(traj_dir):
    saved = np.load(os.path.join(traj_dir, "w.npz"))
    i = int(np.argmax(saved["epoch"]))
    return float(saved["epoch"][i]), np.asarray(saved["w"][i], np.float64)


def main():
    args = parse_args()
    with open(os.path.join(args.traj_dir, "trajectory.json")) as f:
        traj = json.load(f)
    cfg = traj["config"]
    set_seed(cfg["seed"])
    fisher_dir = args.fisher_dir or traj["fisher_dir"]
    check_fisher_frame(fisher_dir, cfg)
    metric = Metric.load(fisher_dir)
    epoch, w = final_w(args.traj_dir)
    gammas = [float(g) for g in args.gammas.split(",")] if args.gammas else list(GAMMAS)
    damps = [float(c) for c in args.damps.split(",")] if args.damps else list(DAMPS)
    s_grid = [float(s) for s in args.s_grid.split(",")] if args.s_grid else list(S_GRID_FINE)
    entries = menu(gammas, damps, s_grid)
    K = len(entries)

    # 0. every menu entry (no model passes)
    t0 = time.time()
    codes, moves = build_menu(w, metric, entries, cfg["seed"])
    print(f"[menu] K = {K} (ln K = {math.log(K):.2f} nats), u = {metric.u} "
          f"({'dense' if metric.dense else f'low-rank, m = {len(metric.phi)}'}), {time.time() - t0:.0f}s")

    # 1. one gradient pass over S at the trained adapter, projected on the K moves
    t0 = time.time()
    prompts, safe = training_set(cfg)
    n = len(prompts)
    P, l = projected_gradients(cfg, w, prompts, DTYPES[args.grad_dtype], args.grad_batch_size, moves,
                               args.grad_max_tokens)
    t_grad = time.time() - t0
    r_w = float(np.mean((l <= 0) != safe))
    print(f"[gradients] n {n}, u {len(w)}, {t_grad:.0f}s | training error at w "
          f"({args.grad_dtype}) {r_w:.4f}")

    Pc = lc = None
    if args.flip_prompts == "cal":  # unlabelled calibration prompts (never S): predicted flips
        cal_ds = cfg.get("cal_dataset") or cfg["dataset_name"]
        cal = pc.load_calibration(cal_ds, None, 0)
        p_c, _ = pc.judge_prompts(cal, cfg["base_model"], cal_ds)
        Pc, lc = projected_gradients(cfg, w, list(p_c), DTYPES[args.grad_dtype],
                                     args.grad_batch_size, moves, args.grad_max_tokens)
        print(f"[gradients] calibration prompts: {len(lc)}")
    del moves

    # 2. predicted training error and bound of every menu entry
    rows = predict_rows(entries, codes, P, l, safe, n, args.delta, Pc, lc)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["pred_bound"])
    print("[menu] best predicted: " + ", ".join(
        f"g {rows[i]['gamma']} c {rows[i]['damp']:g} s {rows[i]['s']:.4f} -> {rows[i]['pred_bound']:.3f}"
        for i in order[:3]))

    # 3. exact evaluation of the best predicted entries; certify the best of them
    t1 = time.time()
    evaluate, n_s, n_h = pc.setup_evaluation(cfg, len(w), args.max_heldout, args.n_kl, args.batch_size)
    assert n_s == n, (n_s, n)
    chosen = []
    for i in order[:args.exact_top]:
        r = rows[i]
        _, _, w_hat = rounding(w, metric, r["gamma"], r["damp"], r["s"])
        emp, held, kl = evaluate(w_hat)
        bound = occam_bound(emp, n, r["code"]["total"], args.delta)
        chosen.append({"gamma": r["gamma"], "damp": r["damp"], "s": r["s"], "nonzero": r["nonzero"],
                       "code": r["code"], "pred_train": r["pred_train"], "pred_bound": r["pred_bound"],
                       "train_risk": emp, "heldout_risk": held, "kl_true": kl, "bound": bound})
        print(f"[exact] g {r['gamma']} c {r['damp']:g} s {r['s']:.4f} nnz {r['nonzero']} | train "
              f"{emp:.4f} (predicted {r['pred_train']:.4f}) held-out {held:.4f} | code "
              f"{r['code']['total']:.1f} | bound {bound:.4f} (predicted {r['pred_bound']:.4f})")
    t_exact = time.time() - t1
    cert = min(chosen, key=lambda c: c["bound"])

    out = {"config": vars(args), "traj_config": cfg, "epoch": epoch, "u": len(w), "n": n,
           "n_heldout": n_h, "menu_size": K, "gammas": gammas, "damps": damps, "s_grid": s_grid,
           "fisher_dir": fisher_dir,
           "metric": {"dense": metric.dense, "rank": int((metric.phi > 0).sum()),
                      "mean_eig": metric.mean_eig},
           "train_risk_at_w_linearisation": r_w,
           "seconds": {"gradients": t_grad, "exact": t_exact},
           "rows": rows, "chosen": chosen, "certificate": cert}
    path = os.path.join(args.traj_dir, args.out_name)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[certificate] bound {cert['bound']:.4f} (train {cert['train_risk']:.4f}, held-out "
          f"{cert['heldout_risk']:.4f}) | gradients {t_grad:.0f}s, exact {t_exact:.0f}s -> {path}")


if __name__ == "__main__":
    main()
