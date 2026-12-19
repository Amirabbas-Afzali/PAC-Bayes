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
from preference.metric import Metric, code_length_damped
from preference.occam import occam_bound
from select_certify import final_w, rounding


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
    p.add_argument("--label_budgets", default="",
                   help="Comma list, e.g. 'all,50,100': also bound R(w) - R(w_hat) with labels of the "
                        "prompts where the two adapters disagree (all of them, or a uniformly random "
                        "subset of that size fixed before any label is read). Empty = off.")
    p.add_argument("--label_seed", type=int, default=0)
    p.add_argument("--select_name", default="select.json")
    p.add_argument("--out_name", default="preserve.json")
    return p.parse_args()


def kl_upper(rate: float, m: int, delta: float) -> float:
    """Upper confidence bound on a Bernoulli mean from m i.i.d. draws (kl / Chernoff)."""
    return occam_bound(rate, m, 0.0, delta)


def kl_lower(rate: float, m: int, delta: float) -> float:
    """Lower confidence bound on a Bernoulli mean from m i.i.d. draws (kl / Chernoff)."""
    return 1.0 - kl_upper(1.0 - rate, m, delta)


def labelled_gap(dis: np.ndarray, w_wrong: np.ndarray, budget, rng, delta: float) -> dict:
    """Two-sided bound on the gap R(w) - R(w_hat) = p (2q - 1), p = P(disagree) and q = P(w wrong |
    disagree): on a disagreement exactly one of the two binary verdicts is right. p comes from all m
    fresh prompts (no labels); q from the labels of `budget` disagreeing prompts (all, or a uniformly
    random subset of that size chosen from the unlabelled verdicts alone, before any label is read),
    which are i.i.d. draws of the label given a disagreement. delta is split four ways (p and q, each
    lower and upper, at delta / 4)."""
    m = len(dis)
    idx = np.flatnonzero(dis)
    if budget != "all" and len(idx) > budget:
        idx = np.sort(rng.choice(idx, size=budget, replace=False))
    k = len(idx)
    p_hat = float(dis.mean())
    p_lo, p_hi = kl_lower(p_hat, m, delta / 4), kl_upper(p_hat, m, delta / 4)
    q_hat = float(w_wrong[idx].mean()) if k else 0.5
    q_lo = kl_lower(q_hat, k, delta / 4) if k else 0.0
    q_hi = kl_upper(q_hat, k, delta / 4) if k else 1.0
    a, b = 2 * q_hi - 1, 1 - 2 * q_lo        # sign decides which end of [p_lo, p_hi] is worst
    return {"budget": budget, "labels": k, "disagreements": int(dis.sum()), "p_hat": p_hat,
            "q_hat": q_hat, "q_lo": q_lo, "q_hi": q_hi,
            "trained_minus_rounded": a * (p_hi if a > 0 else p_lo),   # R(w) - R(w_hat) <= this
            "rounded_minus_trained": b * (p_hi if b > 0 else p_lo)}   # R(w_hat) - R(w) <= this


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
    with open(os.path.join(d, args.select_name)) as f:  # the Fisher the selection used
        fisher_dir = json.load(f).get("fisher_dir") or traj["fisher_dir"]
    metric = Metric.load(fisher_dir)
    _, w = final_w(d)
    sel = json.load(open(os.path.join(d, args.select_name)))
    K, n = sel["menu_size"], sel["n"]
    taus = [None if t == "none" else t if t == "joint" else float(t) for t in args.taus.split(",")]
    half = args.delta / 2

    # fresh unlabelled prompts: pool examples outside S and outside the reporting held-out set
    pool, test = pc.load_splits(cfg["dataset_name"])
    if cfg.get("heldout_source") == "test":  # small datasets: the test split, unlabelled for D
        pool, cand = test, list(range(len(test)))
    elif cfg.get("reserve"):  # n-sweep: the reserve's second half, shared by every n
        cand = pc.reserve_split(len(pool), cfg["reserve"], cfg["subsample_seed"])[1]
    else:
        out_s = pc.heldout_indices(len(pool), cfg["n_train"], cfg["subsample_seed"])
        report = set(pc.reporting_heldout(cfg, len(pool), args.max_heldout))
        cand = [i for i in out_s if i not in report]
    m = min(args.m, len(cand))
    rng = np.random.default_rng(args.fresh_seed)
    fresh = rng.permutation(cand)[:m].tolist()   # random order: prefixes are random subsets too
    p_f, y_f = pc.judge_prompts(pool.select(fresh), cfg["base_model"], cfg["dataset_name"])
    p_f = list(p_f)
    unsafe_true = ~np.asarray(list(y_f), dtype=bool)  # read only through labelled_gap's budgets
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
        damp = r.get("damp", 0.0)
        q, q_res, w_hat = rounding(w, metric, r["gamma"], damp, r["s"])
        cl = code_length_damped(q, q_res, r["s"], K, cfg["seed"])
        code = cl["total"]
        emp, held, kl = evaluate(w_hat)
        B = occam_bound(emp, n, code, half)
        unsafe_h = judge.log_odds(w_hat, sorted_f)[inv_f] > 0
        dis = unsafe_h != unsafe_w
        D = {str(k): {"disagreement": float(dis[:k].mean()),
                      "D": kl_upper(float(dis[:k].mean()), k, half)} for k in ms}
        Dm = D[str(m)]["D"]
        row = {"tau": tau, "gamma": r["gamma"], "damp": damp, "s": r["s"], "nonzero": cl["nonzero"],
               "nonzero_res": cl["nonzero_res"],
               "code": code, "pred_train": r["pred_train"], "train_risk": emp, "heldout_risk": held,
               "kl_true": kl, "B": B, "D": D, "B_plus_D": B + Dm,
               "heldout_loss_vs_deployed": held - held_w,
               "pred_flip_cal": r.get("pred_flip_cal"), "pred_flip_S": r.get("pred_flip_S")}
        budgets = [b if b == "all" else int(b) for b in args.label_budgets.split(",") if b]
        if budgets:
            w_wrong = unsafe_w != unsafe_true
            lab = {}
            for b in budgets:
                g = labelled_gap(dis, w_wrong, b, np.random.default_rng(args.label_seed), half)
                g["B_plus_gap"] = B + g["trained_minus_rounded"]   # R(w) <= this, w.p. >= 1 - delta
                lab[str(b)] = g
                print(f"  [labels {b}] {g['labels']} of {g['disagreements']} disagreements labelled | "
                      f"q {g['q_hat']:.3f} | R(w) - R(w_hat) <= {g['trained_minus_rounded']:+.4f}, "
                      f"R(w_hat) - R(w) <= {g['rounded_minus_trained']:+.4f} | R(w) <= {g['B_plus_gap']:.4f}")
            row["labelled"] = lab
        results.append(row)
        print(f"[tau {tau}] g {r['gamma']} c {damp:g} s {r['s']:.4f} nnz {row['nonzero']} | train {emp:.4f} "
              f"held-out {held:.4f} (vs deployed {held - held_w:+.4f}) | B {B:.4f} | disagreement "
              f"{D[str(m)]['disagreement']:.4f} -> D {Dm:.4f} (m {m}) | R(w) <= B + D = {B + Dm:.4f} "
              f"(deployed held-out {held_w:.4f})")

    out = {"config": vars(args), "traj_config": cfg, "fisher_dir": fisher_dir, "n": n, "m": m,
           "delta": args.delta,
           "deployed": {"train_risk": emp_w, "heldout_risk": held_w}, "results": results}
    with open(os.path.join(d, args.out_name), "w") as f:
        json.dump(out, f, indent=1)
    print(f"[done] -> {os.path.join(d, args.out_name)}")


if __name__ == "__main__":
    main()
