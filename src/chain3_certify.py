"""Three-stage chain-rule behavioural certificate for a trained LoRA (or VeRA) adapter.

The two-stage code (chain_certify.py) codes B (VeRA: lambda_b) in the calibration Fisher at pi_ref,
where B acts only through the random A0. The diagnostic (chain_diagnose.py) showed that this is
where behaviour is lost: only 1-3% of |B|^2 lies in that span, and the part of B that matters acts
through the *trained* A. With B exact, A's change projected onto the stage-2 span keeps almost all
of the trained behaviour. So a third stage re-codes what is left of B in the Fisher at the model the
first two stages describe, where B's gradients act through the moved A:

  stage 1  B            in the calibration Fisher of the first block at pi_ref       -> B1
  stage 2  A - A0       in the Fisher of the second block at (A0, B1)                  -> A_hat
  stage 3  B - B1       in the Fisher of the first block at (A_hat, B1)                -> B_hat = B1 + R

Each stage rounds in whitened coordinates (gamma, resolution s, undamped; exact spike-and-slab /
rank-ordered prior). The prior is valid: every stage's metric is a fixed function of the decoded
earlier stages, pi_ref, the seed and the unlabelled calibration prompts, never of S; each stage pays
its full declared menu (3 x 5 x 33 = 495 entries), ln K1 + ln K2 + ln K3.

Search (any rule may look at S and the calibration prompts; the fresh prompts of D are never used):
stage-1 resolutions --s1_index; for each, stage 2 at the resolutions --s2_index (gamma 1/2) is
expanded; for each such prefix the stage-3 Fisher is computed and stage 3 tried over --gammas x
--s3_index (and R = 0). Every final model's code and calibration disagreement with the trained
adapter are recorded; training error and the bound (delta/2) are computed on the frontier; each cap
tau certifies the best bound within it; D on the fresh prompts as in chain_certify.py.

    python src/chain3_certify.py --traj_dir <LoRA or VeRA run>  -> <run>/chain3_certify.json
"""

import argparse
import json
import math
import os
import time

import numpy as np
from transformers import set_seed

import project_certify as pc
from chain_certify import Signs, a_fisher, blocks
from preference.metric import DAMPS, Metric, code_length_damped
from preference.occam import occam_bound
from preference.whitened import GAMMAS, S_GRID_FINE
from preserve_certify import kl_upper
from select_certify import final_w, training_set


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--taus", default="0.05,0.1,0.12,0.15,0.17,0.2,0.3")
    p.add_argument("--s1_index", type=lambda x: [int(i) for i in x.split(",")], default=[4, 8, 12, 16])
    p.add_argument("--s2_index", type=lambda x: [int(i) for i in x.split(",")], default=[8, 16],
                   help="Stage-2 resolutions expanded into stage 3 (one Fisher each).")
    p.add_argument("--s3_index", type=lambda x: [int(i) for i in x.split(",")],
                   default=[0, 4, 8, 12, 16, 20, 24, 28, 32])
    p.add_argument("--gammas", default="0.5,0.25", help="Stage-3 metric powers searched.")
    p.add_argument("--m", type=int, default=2000)
    p.add_argument("--ms_report", default="500,1000")
    p.add_argument("--max_heldout", type=int, default=2000)
    p.add_argument("--eval_frontier", action="store_true")
    p.add_argument("--out_name", default="chain3_certify.json")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_batch_size", type=int, default=4)
    p.add_argument("--grad_max_tokens", type=int, default=4096)
    p.add_argument("--delta", type=float, default=0.05)
    return p.parse_args()


def main():
    args = parse_args()
    taus = [float(t) for t in args.taus.split(",")]
    gammas = [float(g) for g in args.gammas.split(",")]
    K = len(GAMMAS) * len(DAMPS) * len(S_GRID_FINE)  # each stage's declared menu
    traj = json.load(open(os.path.join(args.traj_dir, "trajectory.json")))
    cfg = traj["config"]
    set_seed(cfg["seed"])
    _, w = final_w(args.traj_dir)
    t0 = time.time()

    fz = np.load(os.path.join(traj["fisher_dir"], "fisher.npz"))
    if "G" not in fz.files:
        raise SystemExit("needs the calibration gradients G (large-frame Fisher)")
    judge = pc.Judge(cfg, args.batch_size)
    one, two = blocks(judge.units)
    if fz["G"].shape[1] != len(w):
        raise SystemExit("Fisher and adapter differ in size")
    m1 = Metric.from_gradients(fz["G"][:, one], fz["l0"])
    del fz
    print(f"[stage 1] u1 = {len(one)}, u2 = {len(two)}; Fisher rank {len(m1.phi)}", flush=True)

    cal = pc.load_calibration(cfg["dataset_name"], None, 0)
    p_cal = list(pc.judge_prompts(cal, cfg["base_model"], cfg["dataset_name"])[0])
    p_s, safe_s = training_set(cfg)
    n = len(p_s)
    pool, _ = pc.load_splits(cfg["dataset_name"])
    h_idx = pc.reporting_heldout(cfg, len(pool), args.max_heldout)
    p_h, y_h = pc.judge_prompts(pool.select(h_idx), cfg["base_model"], cfg["dataset_name"])
    safe_h = np.array(list(y_h), bool)
    if not cfg.get("reserve"):
        raise SystemExit("needs a run with a reserve (fresh prompts for D)")
    fresh_c = pc.reserve_split(len(pool), cfg["reserve"], cfg["subsample_seed"])[1]
    fresh = np.random.default_rng(777).permutation(fresh_c)[:args.m].tolist()
    p_f = list(pc.judge_prompts(pool.select(fresh), cfg["base_model"], cfg["dataset_name"])[0])
    sign = Signs(judge, {"cal": p_cal, "S": p_s, "held": list(p_h), "fresh": p_f})
    err = lambda wv, part, safe: float(np.mean(sign(wv, part) != ~safe))  # noqa: E731

    ref_cal = sign(w, "cal")
    trained = {"train_risk": err(w, "S", safe_s), "heldout_risk": err(w, "held", safe_h)}
    print(f"[trained] train {trained['train_risk']:.3f} held-out {trained['heldout_risk']:.3f}", flush=True)
    out = {"config": vars(args), "traj_config": cfg, "n": n, "K": K, "trained": trained,
           "points": [], "results": []}

    def full(b, a):
        v = np.zeros_like(w)
        v[one], v[two] = b, a
        return v

    def stage_nats(q, q_res, s):  # a later stage: its menu, no second seed code
        cl = code_length_damped(q, q_res, s, K, cfg["seed"])
        return cl["top_nats"] + cl["res_nats"] + math.log(K), cl["nonzero"]

    z1 = m1.project(w[one])
    points = []
    for j1 in args.s1_index:
        s1 = S_GRID_FINE[j1]
        q1, q1r, b1 = m1.quantise(w[one], 0.5, 0.0, s1, z1)
        c1 = code_length_damped(q1, q1r, s1, K, cfg["seed"])
        m2 = a_fisher(cfg, full(b1, 0.0), two, p_cal, args, "second")
        if not len(m2.phi):
            print(f"[stage 1] s {s1:.4g}: B1 = 0, nothing to expand", flush=True)
            continue
        z2 = m2.project(w[two])
        for j2 in args.s2_index:
            s2 = S_GRID_FINE[j2]
            q2, q2r, a_hat = m2.quantise(w[two], 0.5, 0.0, s2, z2)
            code2, nnz2 = stage_nats(q2, q2r, s2)
            t3 = time.time()
            m3 = a_fisher(cfg, full(b1, a_hat), one, p_cal, args, "first")
            r = w[one] - b1
            z3 = m3.project(r)
            share = float(np.dot(m3.lift(z3), m3.lift(z3)) / max(np.dot(r, r), 1e-300))
            print(f"[stage 1-2] s1 {s1:.4g} (code {c1['total']:.0f}, nnz {c1['nonzero']}) s2 {s2:.4g} "
                  f"(code {code2:.0f}, nnz {nnz2}) | stage-3 Fisher rank {len(m3.phi)}, share of "
                  f"|B - B1|^2 in its span {share:.3f}, {time.time() - t3:.0f}s", flush=True)
            cands = [(None, None, np.zeros(len(one)), None)]
            for g3 in gammas:
                for j3 in args.s3_index:
                    q3, q3r, r_hat = m3.quantise(r, g3, 0.0, S_GRID_FINE[j3], z3)
                    cands.append((g3, S_GRID_FINE[j3], r_hat, (q3, q3r)))
            for g3, s3, r_hat, qq in cands:
                wv = full(b1 + r_hat, a_hat)
                if qq is None:
                    code3, nnz3 = math.log(K), 0
                else:
                    code3, nnz3 = stage_nats(qq[0], qq[1], s3)
                pt = {"s1": s1, "nonzero1": c1["nonzero"], "code1": c1["total"],
                      "s2": s2, "nonzero2": nnz2, "code2": code2,
                      "gamma3": g3, "s3": s3, "nonzero3": nnz3, "code3": code3,
                      "share3": share, "code": c1["total"] + code2 + code3,
                      "dis_cal": float(np.mean(sign(wv, "cal") != ref_cal))}
                points.append((pt, wv))
                print(f"   stage 3 g {g3} s {s3 if s3 is None else round(s3, 5)}: code {pt['code']:.0f} "
                      f"(nnz {nnz3}) | disagreement {pt['dis_cal']:.3f}", flush=True)
            del m3
        del m2

    order = sorted(range(len(points)), key=lambda i: (points[i][0]["dis_cal"], points[i][0]["code"]))
    frontier, best = [], float("inf")
    for i in order:
        if points[i][0]["code"] < best:
            frontier.append(i)
            best = points[i][0]["code"]
    for i in frontier:
        pt, wv = points[i]
        pt["train_risk"] = err(wv, "S", safe_s)
        pt["B"] = occam_bound(pt["train_risk"], n, pt["code"], args.delta / 2)
        print(f"[frontier] disagreement {pt['dis_cal']:.3f} code {pt['code']:.0f} | train "
              f"{pt['train_risk']:.3f} | B {pt['B']:.3f}", flush=True)
    out["points"] = [p for p, _ in points]
    ref_f = sign(w, "fresh")

    def held_and_D(wv):
        dis_f = np.asarray(sign(wv, "fresh") != ref_f, np.float64)
        D = {str(mm): {"disagreement": float(dis_f[:mm].mean()),
                       "D": kl_upper(float(dis_f[:mm].mean()), mm, args.delta / 2)}
             for mm in sorted({int(x) for x in args.ms_report.split(",")} | {len(dis_f)})}
        return err(wv, "held", safe_h), D

    if args.eval_frontier:  # reporting only
        for i in frontier:
            pt, wv = points[i]
            pt["heldout_risk"], pt["D"] = held_and_D(wv)
            print(f"[frontier eval] disagreement {pt['dis_cal']:.3f} B {pt['B']:.3f} | held-out "
                  f"{pt['heldout_risk']:.3f} | D {pt['D'][str(len(ref_f))]['D']:.3f}", flush=True)

    stem = args.out_name.removesuffix(".json")
    for tau in taus:
        ok = [i for i in frontier if points[i][0]["dis_cal"] <= tau]
        if not ok:
            out["results"].append({"tau": tau, "status": "no rounding within tau",
                                   "min_disagreement": min(p["dis_cal"] for p, _ in points)})
            print(f"[tau {tau}] none", flush=True)
            continue
        i = min(ok, key=lambda k: points[k][0]["B"])
        pt, wv = points[i]
        held, D = (pt["heldout_risk"], pt["D"]) if "heldout_risk" in pt else held_and_D(wv)
        mm = str(len(ref_f))
        out["results"].append({"tau": tau, **pt, "heldout_risk": held, "D": D,
                               "test_error_upper": trained["heldout_risk"] + D[mm]["D"]})
        np.save(os.path.join(args.traj_dir, f"{stem}_w_hat_tau{tau}.npy"), wv)
        print(f"[tau {tau}] B {pt['B']:.3f} (train {pt['train_risk']:.3f}, code {pt['code']:.0f}) | "
              f"held-out {held:.3f} (trained {trained['heldout_risk']:.3f}) | D {D[mm]['D']:.3f}", flush=True)

    out["seconds"] = time.time() - t0
    with open(os.path.join(args.traj_dir, args.out_name), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"-> {os.path.join(args.traj_dir, args.out_name)} ({out['seconds'] / 60:.0f} min)")


if __name__ == "__main__":
    main()
