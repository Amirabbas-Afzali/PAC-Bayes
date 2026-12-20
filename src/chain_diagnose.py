"""Where does the chain-rule code lose the trained adapter's behaviour? (diagnostic, no rounding)

Evaluates a few models built from the trained LoRA / VeRA adapter w = (w1, w2) (LoRA: w1 = B,
w2 = A - A0; VeRA: w1 = lambda_b, w2 = lambda_d - d0), each against the trained adapter:

    pi_ref            (0, 0)
    B_A0              (w1, 0)                  stage 1 exact, stage 2 at its origin
    PB_A0             (P1 w1, 0)               w1 projected onto the stage-1 calibration span
    PB_A              (P1 w1, w2)              projected w1 with the trained w2
    B_P2A             (w1, P2(w1) w2)          exact w1, w2 projected onto the stage-2 span at (w1, 0)
    PB_P2A            (P1 w1, P2(P1 w1) w2)    both projected: the chain-rule code's s -> 0 limit
                                               (undamped, c = 0), i.e. the best it can do
    trained           (w1, w2)

P1 = projection onto the non-flat eigenvectors of the calibration Fisher at pi_ref (stage-1 block);
P2(v) = the same for the stage-2 block's Fisher at (v, 0). For each model: disagreement with the
trained adapter on the calibration prompts and on the fresh prompts, training error and held-out
error. Reporting only; nothing here is certified.

Reading: PB_A close to trained -> the calibration span keeps what w1 needs, and stage 2 (coding w2
at (P1 w1, 0)) is what loses behaviour. PB_A far from trained -> the stage-1 span is the bottleneck
(more calibration prompts / damping in stage 1). B_P2A vs PB_P2A separates the two stages' spans.

    python src/chain_diagnose.py --traj_dir <LoRA or VeRA run>   -> <run>/chain_diagnose.json
"""

import argparse
import json
import os
import time

import numpy as np
from transformers import set_seed

import project_certify as pc
from chain_certify import Signs, a_fisher, blocks
from preference.metric import Metric
from select_certify import final_w, training_set


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--m", type=int, default=2000)
    p.add_argument("--max_heldout", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_batch_size", type=int, default=4)
    p.add_argument("--grad_max_tokens", type=int, default=4096)
    return p.parse_args()


def span_projection(metric: Metric, v: np.ndarray) -> np.ndarray:
    """V V^T v: the part of v in the span of the metric's non-flat eigenvectors."""
    return metric.lift(metric.project(v))


def main():
    args = parse_args()
    traj = json.load(open(os.path.join(args.traj_dir, "trajectory.json")))
    cfg = traj["config"]
    set_seed(cfg["seed"])
    _, w = final_w(args.traj_dir)
    t0 = time.time()

    fz = np.load(os.path.join(traj["fisher_dir"], "fisher.npz"))
    judge = pc.Judge(cfg, args.batch_size)
    one, two = blocks(judge.units)
    m1 = Metric.from_gradients(fz["G"][:, one], fz["l0"])
    del fz

    cal = pc.load_calibration(cfg["dataset_name"], None, 0)
    p_cal = list(pc.judge_prompts(cal, cfg["base_model"], cfg["dataset_name"])[0])
    p_s, safe_s = training_set(cfg)
    pool, _ = pc.load_splits(cfg["dataset_name"])
    h_idx = pc.reporting_heldout(cfg, len(pool), args.max_heldout)
    p_h, y_h = pc.judge_prompts(pool.select(h_idx), cfg["base_model"], cfg["dataset_name"])
    safe_h = np.array(list(y_h), bool)
    fresh_c = pc.reserve_split(len(pool), cfg["reserve"], cfg["subsample_seed"])[1]
    fresh = np.random.default_rng(777).permutation(fresh_c)[:args.m].tolist()
    p_f = list(pc.judge_prompts(pool.select(fresh), cfg["base_model"], cfg["dataset_name"])[0])
    sign = Signs(judge, {"cal": p_cal, "S": p_s, "held": list(p_h), "fresh": p_f})

    def build(v1, v2):
        v = np.zeros_like(w)
        v[one], v[two] = v1, v2
        return v

    w1, w2 = w[one], w[two]
    pw1 = span_projection(m1, w1)
    print(f"[stage 1] u1 = {len(one)}, rank {len(m1.phi)}; share of |w1|^2 in the span "
          f"{np.dot(pw1, pw1) / np.dot(w1, w1):.4f}", flush=True)

    def stage2(v1, label):
        m2 = a_fisher(cfg, build(v1, 0.0), two, p_cal, args)
        pw2 = span_projection(m2, w2)
        share = float(np.dot(pw2, pw2) / max(np.dot(w2, w2), 1e-300))
        print(f"[stage 2 at {label}] rank {len(m2.phi)}; share of |w2|^2 in the span {share:.4f}",
              flush=True)
        return pw2, {"rank": len(m2.phi), "share_sq_norm": share}

    p2_exact, info_exact = stage2(w1, "(w1, 0)")
    p2_proj, info_proj = stage2(pw1, "(P1 w1, 0)")

    models = {"pi_ref": build(0.0, 0.0), "B_A0": build(w1, 0.0), "PB_A0": build(pw1, 0.0),
              "PB_A": build(pw1, w2), "B_P2A": build(w1, p2_exact), "PB_P2A": build(pw1, p2_proj),
              "trained": w}
    ref = {k: sign(w, k) for k in ("cal", "fresh")}
    rows = {}
    for name, v in models.items():
        r = {"dis_cal": float(np.mean(sign(v, "cal") != ref["cal"])),
             "dis_fresh": float(np.mean(sign(v, "fresh") != ref["fresh"])),
             "train_risk": float(np.mean(sign(v, "S") != ~safe_s)),
             "heldout_risk": float(np.mean(sign(v, "held") != ~safe_h))}
        rows[name] = r
        print(f"  {name:8s} dis cal {r['dis_cal']:.3f} fresh {r['dis_fresh']:.3f} | train "
              f"{r['train_risk']:.3f} held-out {r['heldout_risk']:.3f}", flush=True)

    out = {"traj_config": cfg, "u1": len(one), "u2": len(two), "rank1": len(m1.phi),
           "share1_sq_norm": float(np.dot(pw1, pw1) / np.dot(w1, w1)),
           "stage2_at_w1": info_exact, "stage2_at_Pw1": info_proj, "models": rows,
           "seconds": time.time() - t0}
    with open(os.path.join(args.traj_dir, "chain_diagnose.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"-> {os.path.join(args.traj_dir, 'chain_diagnose.json')} ({out['seconds'] / 60:.0f} min)")


if __name__ == "__main__":
    main()
