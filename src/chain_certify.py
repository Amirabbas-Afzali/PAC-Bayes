"""Chain-rule behavioural certificate for a trained LoRA (or VeRA) adapter.

The single-step behavioural code linearises at pi_ref, where LoRA's A (behind B0 = 0) and VeRA's
lambda_d (behind lambda_b = 0) have zero gradient, so it cannot describe what these coordinates do.
The chain-rule code describes the adapter in two stages, each in a behavioural metric:
  stage 1  the "first" block (LoRA B / VeRA lambda_b) in the calibration Fisher at pi_ref,
  stage 2  the "second" block's change (LoRA A - A0 / VeRA lambda_d - d0) in the calibration Fisher
           at the model the decoded stage 1 describes, (A0, B_hat), where it does change behaviour.
Each stage rounds in whitened coordinates (preference.metric: metric power gamma, damping c,
resolution s, exact spike-and-slab / rank-ordered prior). The prior is valid: stage 2's metric is a
fixed function of the decoded B_hat and the unlabelled calibration prompts, never of S; both menus
(3 x 5 x 33 entries each) are fixed in advance and the code pays ln K1 + ln K2.

Selection (any rule may look at S and the calibration prompts; the fresh prompts of D are never
used): stage 1 takes, for each (gamma, c), the coarsest resolution whose model (A0, B_hat)
disagrees with (A0, B) on at most tau/2 of the calibration prompts, and keeps the shortest code;
stage 2 does the same for the final model against the trained adapter (at most tau), and keeps the
best bound. Each check is one exact forward pass over the calibration prompts (bisection over s).

Certificate (delta split in two, as preserve_certify.py): B = kl-inverse Occam bound of the chosen
adapter at delta/2, and its certified loss D against the trained adapter: kl upper bound on their
disagreement on m fresh unlabelled prompts at delta/2. Writes <traj_dir>/chain_certify.json.

    python src/chain_certify.py --traj_dir <LoRA run> --taus 0.05,0.1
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
from preserve_certify import kl_upper
from select_certify import final_w, training_set

SECOND = ("lora_A", "vera_lambda_d")  # zero gradient at pi_ref: coded in stage 2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--taus", default="0.05,0.1", help="Caps on disagreement with the trained adapter "
                                                      "(calibration prompts).")
    p.add_argument("--gammas", default="0.5,0.25", help="Metric powers searched (menu: all GAMMAS).")
    p.add_argument("--damps", default="0,0.01", help="Dampings searched (menu: all DAMPS).")
    p.add_argument("--m", type=int, default=2000, help="Fresh unlabelled prompts for D.")
    p.add_argument("--ms_report", default="500,1000")
    p.add_argument("--max_heldout", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_batch_size", type=int, default=4)
    p.add_argument("--grad_max_tokens", type=int, default=4096)
    p.add_argument("--delta", type=float, default=0.05)
    return p.parse_args()


def blocks(units):
    """Index sets of the stage-1 and stage-2 coordinates of w (unit order)."""
    one, two, start = [], [], 0
    for name, p in units:
        (two if any(k in name for k in SECOND) else one).extend(range(start, start + p.numel()))
        start += p.numel()
    return np.array(one), np.array(two)


class Signs:
    """Verdicts (unsafe = log-odds > 0) of any adapter on fixed prompt sets, from one judge."""

    def __init__(self, judge, sets: dict):
        self.judge, self.sets = judge, {k: pc.by_length(list(v)) for k, v in sets.items()}

    def __call__(self, w, name):
        sorted_p, inv = self.sets[name]
        return self.judge.log_odds(np.asarray(w, np.float64), sorted_p)[inv] > 0


def coarsest_within(feasible, n_grid):
    """Largest grid index j with feasible(j) (feasibility assumed to shrink as s grows), by
    bisection; None if even the finest resolution is infeasible."""
    if not feasible(0):
        return None
    lo, hi = 0, n_grid  # feasible(lo), hi: first index known infeasible (or past the end)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


def a_fisher(cfg, w_stage1, two_idx, prompts, args):
    """Calibration gradients of the verdict w.r.t. the stage-2 block at the model w_stage1 (stage 2
    at its origin) and the metric they define."""
    model = pc.build_judge_model(cfg).to(torch.float32).eval()
    units = adapter_units(model, cfg["weight_tying"])
    pc.check_origin(units, cfg)
    set_w(units, torch.tensor(w_stage1))
    sub = [(n, p) for n, p in units if any(k in n for k in SECOND)]
    tok = pc.load_tokenizer(cfg["base_model"], fix_mistral_regex=True)
    sorted_p, _ = pc.by_length(prompts)
    G, l0 = per_example_gradients(model, sub, tok, sorted_p, *verdict_token_ids(tok),
                                  args.grad_batch_size, pc.MAX_MODEL_LEN[cfg["dataset_name"]],
                                  add_special_tokens=True, out_dtype=np.float32,
                                  max_batch_tokens=args.grad_max_tokens)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if G.shape[1] != len(two_idx):
        raise SystemExit("stage-2 block size mismatch")
    return Metric.from_gradients(G, l0)  # row order is irrelevant to F


def main():
    args = parse_args()
    taus = [float(t) for t in args.taus.split(",")]
    gammas = [float(g) for g in args.gammas.split(",")]
    damps = [float(c) for c in args.damps.split(",")]
    K1 = K2 = len(GAMMAS) * len(DAMPS) * len(S_GRID_FINE)  # the declared menus
    with open(os.path.join(args.traj_dir, "trajectory.json")) as f:
        traj = json.load(f)
    cfg = traj["config"]
    set_seed(cfg["seed"])
    _, w = final_w(args.traj_dir)
    t0 = time.time()

    # stage-1 metric: the run's calibration Fisher at pi_ref, restricted to the stage-1 block
    fz = np.load(os.path.join(traj["fisher_dir"], "fisher.npz"))
    if "G" not in fz.files:
        raise SystemExit("needs the calibration gradients G (large-frame Fisher)")
    judge = pc.Judge(cfg, args.batch_size)
    one, two = blocks(judge.units)
    G = fz["G"]
    if G.shape[1] != len(w):
        raise SystemExit("Fisher and adapter differ in size")
    if np.abs(G[:, two]).max() > 0:
        print("[warn] stage-2 block has non-zero gradient at pi_ref")
    m1 = Metric.from_gradients(G[:, one], fz["l0"])
    del G, fz
    print(f"[stage 1] u1 = {len(one)}, u2 = {len(two)}; Fisher rank {len(m1.phi)}", flush=True)

    # prompts: calibration (selection), S (training error), held-out (report), fresh (D only)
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
    w1 = np.zeros_like(w)
    w1[one] = w[one]  # (A0, B): stage 1 exact, stage 2 at its origin
    sign1_cal = sign(w1, "cal")
    print(f"[trained] train {trained['train_risk']:.3f} held-out {trained['heldout_risk']:.3f} | "
          f"(A0, B): disagreement {np.mean(sign1_cal != ref_cal):.3f} with it on calibration", flush=True)
    z1 = m1.project(w[one])
    out = {"config": vars(args), "traj_config": cfg, "n": n, "K1": K1, "K2": K2,
           "trained": trained, "results": []}
    cache2 = {}

    for tau in taus:
        # ---- stage 1: B_hat close to B, shortest code
        best1 = None
        for g in gammas:
            for c in damps:
                memo = {}

                def ok1(j, g=g, c=c, memo=memo):
                    if j not in memo:
                        q, qr, b_hat = m1.quantise(w[one], g, c, S_GRID_FINE[j], z1)
                        wv = np.zeros_like(w)
                        wv[one] = b_hat
                        dis = float(np.mean(sign(wv, "cal") != sign1_cal))
                        memo[j] = (dis <= tau / 2, dis, q, qr, b_hat)
                    return memo[j][0]

                j = coarsest_within(ok1, len(S_GRID_FINE))
                if j is None:
                    continue
                _, dis, q, qr, b_hat = memo[j]
                code = code_length_damped(q, qr, S_GRID_FINE[j], K1, cfg["seed"])
                print(f"[tau {tau} stage 1] g {g} c {c:g} s {S_GRID_FINE[j]:.4f}: code "
                      f"{code['total']:.0f} nats, nnz {code['nonzero']}, disagreement {dis:.3f}",
                      flush=True)
                if best1 is None or code["total"] < best1["code"]["total"]:
                    best1 = {"gamma": g, "damp": c, "s": S_GRID_FINE[j], "code": code,
                             "dis_stage1": dis, "b_hat": b_hat}
        if best1 is None:
            out["results"].append({"tau": tau, "status": "no stage-1 rounding within tau/2"})
            continue

        # ---- stage 2: the A-block in the Fisher at (A0, B_hat)
        key = (best1["gamma"], best1["damp"], best1["s"])
        w1h = np.zeros_like(w)
        w1h[one] = best1["b_hat"]
        if key not in cache2:
            t1 = time.time()
            cache2[key] = a_fisher(cfg, w1h, two, p_cal, args)
            print(f"[stage 2] Fisher at (A0, B_hat): rank {len(cache2[key].phi)}, "
                  f"{time.time() - t1:.0f}s", flush=True)
        m2 = cache2[key]
        best = None
        if len(m2.phi) == 0:  # B_hat = 0: A has no effect again, stage 2 codes only "A = A0"
            dis = float(np.mean(sign(w1h, "cal") != ref_cal))
            if dis <= tau:
                tr = err(w1h, "S", safe_s)
                total = best1["code"]["total"] + math.log(K2)
                best = {"gamma2": None, "damp2": None, "s2": None, "code_total": total,
                        "code_stage1": best1["code"]["total"], "code_stage2": math.log(K2),
                        "nonzero_stage2": 0, "train_risk": tr,
                        "B": occam_bound(tr, n, total, args.delta / 2), "dis_cal": dis,
                        "w_hat": w1h.copy()}
        z2 = m2.project(w[two]) if len(m2.phi) else None
        for g in (gammas if len(m2.phi) else []):
            for c in damps:
                memo = {}

                def ok2(j, g=g, c=c, memo=memo):
                    if j not in memo:
                        q, qr, a_hat = m2.quantise(w[two], g, c, S_GRID_FINE[j], z2)
                        wv = w1h.copy()
                        wv[two] = a_hat
                        dis = float(np.mean(sign(wv, "cal") != ref_cal))
                        memo[j] = (dis <= tau, dis, q, qr, wv)
                    return memo[j][0]

                j = coarsest_within(ok2, len(S_GRID_FINE))
                if j is None:
                    print(f"[tau {tau} stage 2] g {g} c {c:g}: none within tau", flush=True)
                    continue
                _, dis, q, qr, wv = memo[j]
                c2 = code_length_damped(q, qr, S_GRID_FINE[j], K2, cfg["seed"])
                total = best1["code"]["total"] + c2["top_nats"] + c2["res_nats"] + math.log(K2)
                tr = err(wv, "S", safe_s)
                bound = occam_bound(tr, n, total, args.delta / 2)
                print(f"[tau {tau} stage 2] g {g} c {c:g} s {S_GRID_FINE[j]:.4f}: code {total:.0f} "
                      f"nats (stage 2 {c2['top_nats'] + c2['res_nats']:.0f}, nnz {c2['nonzero']}) | "
                      f"train {tr:.3f} disagreement {dis:.3f} | B {bound:.3f}", flush=True)
                if best is None or bound < best["B"]:
                    best = {"gamma2": g, "damp2": c, "s2": S_GRID_FINE[j], "code_total": total,
                            "code_stage1": best1["code"]["total"],
                            "code_stage2": c2["top_nats"] + c2["res_nats"] + math.log(K2),
                            "nonzero_stage2": c2["nonzero"], "train_risk": tr, "B": bound,
                            "dis_cal": dis, "w_hat": wv}
        if best is None:
            out["results"].append({"tau": tau, "stage1": {k: v for k, v in best1.items()
                                                          if k != "b_hat"},
                                   "status": "no stage-2 rounding within tau"})
            continue

        # ---- report: held-out error, and D on the fresh prompts (never used above)
        wv = best.pop("w_hat")
        held = err(wv, "held", safe_h)
        dis_f = np.asarray(sign(wv, "fresh") != sign(w, "fresh"), np.float64)
        D = {str(mm): {"disagreement": float(dis_f[:mm].mean()),
                       "D": kl_upper(float(dis_f[:mm].mean()), mm, args.delta / 2)}
             for mm in sorted({int(x) for x in args.ms_report.split(",")} | {len(dis_f)})}
        res = {"tau": tau, "stage1": {k: v for k, v in best1.items() if k != "b_hat"}, **best,
               "heldout_risk": held, "D": D,
               "test_error_upper": trained["heldout_risk"] + D[str(len(dis_f))]["D"]}
        np.save(os.path.join(args.traj_dir, f"chain_w_hat_tau{tau}.npy"), wv)
        print(f"[tau {tau}] B {best['B']:.3f} (train {best['train_risk']:.3f}, code "
              f"{best['code_total']:.0f} nats = {best['code_stage1']:.0f} + {best['code_stage2']:.0f}) | "
              f"held-out {held:.3f} (trained {trained['heldout_risk']:.3f}) | D "
              f"{D[str(len(dis_f))]['D']:.3f} on {len(dis_f)} fresh prompts", flush=True)
        out["results"].append(res)

    out["seconds"] = time.time() - t0
    with open(os.path.join(args.traj_dir, "chain_certify.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"-> {os.path.join(args.traj_dir, 'chain_certify.json')} ({out['seconds'] / 60:.0f} min)")


if __name__ == "__main__":
    main()
