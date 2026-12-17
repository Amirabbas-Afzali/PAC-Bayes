"""Certify a rounded adapter AND its loss against the deployed (unrounded) adapter, jointly.

    uv run python src/preserve_certify.py \\
        --traj_dir experiments/<dataset>/<model>/trajectory/loraxs_r2_n_8000_e6_s_1 --taus none,0.02

Needs select.json (step 14: predicted training errors of the 99 roundings, from one gradient pass).
For each cap tau fixed in advance ("none" = no cap), the rounding w_hat is the best predicted bound
among roundings whose predicted training-error increase is at most tau. Then, with delta split in two
(union bound), with probability >= 1 - delta both hold:

    (1) PAC-Bayes on S (delta/2):        R(w_hat) <= B
    (2) disagreement on m fresh prompts (delta/2):
                                          P(w_hat(x) != w(x)) <= D        (kl upper confidence bound)

and |R(w_hat) - R(w)| <= P(w_hat(x) != w(x)), so: loss against the deployed model <= D and
R(w) <= B + D. The fresh prompts are unlabelled pool examples outside S and outside the labelled
held-out set used for reporting (and the calibration split, which is another split). Each tau is a
separate certificate (fix one in practice; reporting several is for illustration).
Writes <traj_dir>/preserve.json.
"""

import argparse
import json
import math
import os

import numpy as np
from transformers import set_seed

import project_certify as pc
from preference.occam import occam_bound
from preference.whitened import code_length_v2
from select_certify import flip_data, rounding


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--taus", default="none,0.01,0.02,0.05")
    p.add_argument("--m", type=int, default=2000, help="Fresh unlabelled prompts for (2).")
    p.add_argument("--ms_report", default="500,1000", help="Also report D on these prefixes.")
    p.add_argument("--fresh_seed", type=int, default=777)
    p.add_argument("--max_heldout", type=int, default=2000)
    p.add_argument("--n_kl", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--select_name", default="select.json")
    p.add_argument("--out_name", default="preserve.json")
    return p.parse_args()


def kl_upper(rate: float, m: int, delta: float) -> float:
    """Upper confidence bound on a Bernoulli mean from m i.i.d. draws (kl / Chernoff)."""
    return occam_bound(rate, m, 0.0, delta)


def pick(rows, r_lin, tau, n=None, m=None, half=None):
    """tau a number: best predicted bound within the training-error cap; None: no cap; "joint": the
    rounding with the best predicted joint certificate, B(delta/2) + D(delta/2), with B from the
    predicted training error and D from the predicted share of flipped calibration prompts (both
    from select_certify's gradient passes; no fresh prompt is looked at)."""
    if tau == "joint":
        if "pred_flip_cal" not in rows[0]:
            raise SystemExit("--taus joint needs select_certify --flip_prompts cal")
        return min(rows, key=lambda r: occam_bound(r["pred_train"], n, r["code"]["total"], half)
                   + kl_upper(r["pred_flip_cal"], m, half))
    ok = [r for r in rows if tau is None or r["pred_train"] - r_lin <= tau + 1e-12]
    return min(ok, key=lambda r: r["pred_bound"]) if ok else None


def main():
    args = parse_args()
    d = args.traj_dir
    traj = json.load(open(os.path.join(d, "trajectory.json")))
    cfg = traj["config"]
    set_seed(cfg["seed"])
    F = np.load(os.path.join(traj["fisher_dir"], "fisher.npz"))["F"]
    sv = np.load(os.path.join(d, "w.npz"))
    w = np.asarray(sv["w"][int(np.argmax(sv["epoch"]))], np.float64)
    sel = json.load(open(os.path.join(d, args.select_name)))
    K, n = sel["menu_size"], sel["n"]
    taus = [None if t == "none" else t if t == "joint" else float(t) for t in args.taus.split(",")]
    cal, cache = flip_data(traj, sel.get("kappas", [0.0])), {}
    half = args.delta / 2

    # fresh unlabelled prompts: pool examples outside S and outside the reporting held-out set
    pool, _ = pc.load_splits(cfg["dataset_name"])
    if cfg.get("reserve"):  # n-sweep: the reserve's second half, shared by every n
        cand = pc.reserve_split(len(pool), cfg["reserve"], cfg["subsample_seed"])[1]
    else:
        out_s = pc.heldout_indices(len(pool), cfg["n_train"], cfg["subsample_seed"])
        report = set(pc.reporting_heldout(cfg, len(pool), args.max_heldout))
        cand = [i for i in out_s if i not in report]
    m = min(args.m, len(cand))
    rng = np.random.default_rng(args.fresh_seed)
    fresh = rng.permutation(cand)[:m].tolist()   # random order: prefixes are random subsets too
    p_f, _ = pc.judge_prompts(pool.select(fresh), cfg["base_model"], cfg["dataset_name"])
    p_f = list(p_f)
    sorted_f, inv_f = pc.by_length(p_f)
    print(f"[data] fresh unlabelled prompts: {m} (of {len(cand)} available)")

    evaluate, n_s, n_h = pc.setup_evaluation(cfg, len(w), args.max_heldout, args.n_kl, args.batch_size)
    judge = pc.Judge(cfg, args.batch_size)
    unsafe_w = judge.log_odds(w, sorted_f)[inv_f] > 0
    emp_w, held_w, _ = evaluate(w)
    print(f"[deployed w] train {emp_w:.4f} held-out {held_w:.4f}")

    ms = sorted({int(x) for x in args.ms_report.split(",") if int(x) < m} | {m})
    results = []
    for tau in taus:
        r = pick(sel["rows"], sel["train_risk_at_w_linearisation"], tau, n, m, half)
        if r is None:
            print(f"[tau {tau}] no rounding within the cap")
            continue
        kap = r.get("kappa", 0.0)
        q, w_hat, st = rounding(w, F, r["gamma"], kap, r["s"], cal, cache)
        code = code_length_v2(q, st, K, cfg["seed"])["total"]
        emp, held, kl = evaluate(w_hat)
        B = occam_bound(emp, n, code, half)
        unsafe_h = judge.log_odds(w_hat, sorted_f)[inv_f] > 0
        dis = unsafe_h != unsafe_w
        D = {str(k): {"disagreement": float(dis[:k].mean()),
                      "D": kl_upper(float(dis[:k].mean()), k, half)} for k in ms}
        Dm = D[str(m)]["D"]
        row = {"tau": tau, "gamma": r["gamma"], "kappa": kap, "s": r["s"], "nonzero": int(np.count_nonzero(q)),
               "code": code, "pred_train": r["pred_train"], "train_risk": emp, "heldout_risk": held,
               "kl_true": kl, "B": B, "D": D, "B_plus_D": B + Dm,
               "heldout_loss_vs_deployed": held - held_w,
               "pred_flip_cal": r.get("pred_flip_cal"), "pred_flip_S": r.get("pred_flip_S")}
        results.append(row)
        print(f"[tau {tau}] g {r['gamma']} s {r['s']:.4f} nnz {row['nonzero']} | train {emp:.4f} "
              f"held-out {held:.4f} (vs deployed {held - held_w:+.4f}) | B {B:.4f} | disagreement "
              f"{D[str(m)]['disagreement']:.4f} -> D {Dm:.4f} (m {m}) | R(w) <= B + D = {B + Dm:.4f} "
              f"(deployed held-out {held_w:.4f})")

    out = {"config": vars(args), "traj_config": cfg, "n": n, "m": m, "delta": args.delta,
           "deployed": {"train_risk": emp_w, "heldout_risk": held_w}, "results": results}
    with open(os.path.join(d, args.out_name), "w") as f:
        json.dump(out, f, indent=1)
    print(f"[done] -> {os.path.join(d, args.out_name)}")


if __name__ == "__main__":
    main()
