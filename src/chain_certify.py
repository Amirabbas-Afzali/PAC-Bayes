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
used). Stage 1 cannot be judged on its own: (A0, B) is itself close to pi_ref, since B acts through
the random A0, so only the final model tells whether B_hat kept what A needs. So the script traces
the trade-off: for a few stage-1 resolutions it computes the Fisher at (A0, B_hat) and a grid of
stage-2 roundings, and records each final model's code and its disagreement with the trained
adapter on the calibration prompts (one forward pass each); training error and the bound are
computed for the frontier (shortest code at each disagreement), and for each cap tau the best bound
among frontier points within it is certified.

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
from select_certify import check_fisher_frame, final_w, training_set

SECOND = ("lora_A", "vera_lambda_d")  # zero gradient at pi_ref: coded in stage 2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--taus", default="0.05,0.1,0.15,0.2",
                   help="Caps on disagreement with the trained adapter (calibration prompts).")
    p.add_argument("--s1_index", type=lambda x: [int(i) for i in x.split(",")], default=[0, 4, 8, 12, 16, 20],
                   help="Stage-1 resolutions searched (indices into S_GRID_FINE; one Fisher each).")
    p.add_argument("--s2_index", type=lambda x: [int(i) for i in x.split(",")],
                   default=[0, 4, 8, 12, 16, 20, 24, 28, 32], help="Stage-2 resolutions searched.")
    p.add_argument("--gammas", default="0.5,0.25", help="Metric powers searched (menu: all GAMMAS).")
    p.add_argument("--damps", default="0", help="Stage-1 dampings searched (menu: all DAMPS; stage 2 "
                                                 "undamped: the pilot's span already holds A's effect).")
    p.add_argument("--m", type=int, default=2000, help="Fresh unlabelled prompts for D.")
    p.add_argument("--ms_report", default="500,1000")
    p.add_argument("--max_heldout", type=int, default=2000)
    p.add_argument("--eval_frontier", action="store_true",
                   help="also measure held-out error and D for every frontier point (reporting only)")
    p.add_argument("--out_name", default="chain_certify.json")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_batch_size", type=int, default=4)
    p.add_argument("--grad_max_tokens", type=int, default=4096)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--fisher_dir", default=None,
                   help="Stage-1 Fisher from elsewhere (same model, adapter and seed; e.g. computed on "
                        "another dataset's calibration prompts). Its calibration prompts are then used "
                        "for every later stage too.")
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


def coarsest_within(feasible, n_grid):  # (kept for reference; the frontier search replaced it)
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


def cal_max_len(cfg, cal_ds):
    return pc.MAX_MODEL_LEN.get(cal_ds) or pc.MAX_MODEL_LEN[cfg["dataset_name"]]


def eval_data(cfg, traj, args):
    """Everything but the model: the stage-1 Fisher's directory and calibration dataset, the
    calibration prompts (those of that Fisher, used by every stage and for selection), S, the
    labelled held-out prompts (reporting) and the fresh unlabelled prompts (D only).

    Held-out and fresh prompts come from the reserve (n-sweep runs) or, for runs trained on a whole
    small pool (heldout_source = test), from the dataset's own test split, as preserve_certify does."""
    fisher_dir = getattr(args, "fisher_dir", None) or traj["fisher_dir"]
    if fisher_dir != traj["fisher_dir"]:
        check_fisher_frame(fisher_dir, cfg)
    meta = os.path.join(fisher_dir, "fisher_meta.json")
    fds = json.load(open(meta))["config"].get("dataset_name") if os.path.exists(meta) else None
    cal_ds = fds or cfg.get("cal_dataset") or cfg["dataset_name"]
    cal = pc.load_calibration(cal_ds, None, 0)
    p_cal = list(pc.judge_prompts(cal, cfg["base_model"], cal_ds)[0])
    p_s, safe_s = training_set(cfg)
    pool, test = pc.load_splits(cfg["dataset_name"])
    if cfg.get("heldout_source") == "test":
        h_ds = test
        if args.max_heldout and args.max_heldout < len(test):  # the subset setup_evaluation uses
            h_ds = test.select(sorted(np.random.default_rng(54321).choice(
                len(test), size=args.max_heldout, replace=False).tolist()))
        f_ds, cand = test, list(range(len(test)))
    else:
        h_ds = pool.select(pc.reporting_heldout(cfg, len(pool), args.max_heldout))
        if not cfg.get("reserve"):
            raise SystemExit("needs a run with a reserve (fresh prompts for D)")
        f_ds, cand = pool, pc.reserve_split(len(pool), cfg["reserve"], cfg["subsample_seed"])[1]
    p_h, y_h = pc.judge_prompts(h_ds, cfg["base_model"], cfg["dataset_name"])
    fresh = np.random.default_rng(777).permutation(cand)[:args.m].tolist()
    p_f = list(pc.judge_prompts(f_ds.select(fresh), cfg["base_model"], cfg["dataset_name"])[0])
    print(f"[data] calibration {len(p_cal)} ({cal_ds.split('/')[-1]}) | S {len(p_s)} | held-out "
          f"{len(p_h)} | fresh {len(p_f)}", flush=True)
    return {"fisher_dir": fisher_dir, "cal_ds": cal_ds, "p_cal": p_cal, "p_s": p_s, "safe_s": safe_s,
            "p_h": list(p_h), "safe_h": np.array(list(y_h), bool), "p_f": p_f}


def a_fisher(cfg, w_stage1, two_idx, prompts, args, which="second", cal_ds=None):
    """Calibration gradients of the verdict w.r.t. one block (default: the stage-2 block) at the
    model w_stage1 and the metric they define. two_idx: that block's coordinates (size check)."""
    model = pc.build_judge_model(cfg).to(torch.float32).eval()
    units = adapter_units(model, cfg["weight_tying"])
    pc.check_origin(units, cfg)
    set_w(units, torch.tensor(w_stage1))
    sub = [(n, p) for n, p in units if any(k in n for k in SECOND) == (which == "second")]
    tok = pc.load_tokenizer(cfg["base_model"], fix_mistral_regex=True)
    sorted_p, _ = pc.by_length(prompts)
    G, l0 = per_example_gradients(model, sub, tok, sorted_p, *verdict_token_ids(tok),
                                  args.grad_batch_size, cal_max_len(cfg, cal_ds or cfg["dataset_name"]),
                                  add_special_tokens=True, out_dtype=np.float32,
                                  max_batch_tokens=args.grad_max_tokens)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if G.shape[1] != len(two_idx):
        raise SystemExit(f"{which} block size mismatch")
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

    # data first: the stage-1 Fisher may come from elsewhere (--fisher_dir), with its own prompts
    data = eval_data(cfg, traj, args)
    p_cal, p_s, safe_s, safe_h = data["p_cal"], data["p_s"], data["safe_s"], data["safe_h"]
    p_h, p_f, cal_ds = data["p_h"], data["p_f"], data["cal_ds"]
    n = len(p_s)

    # stage-1 metric: the calibration Fisher at pi_ref, restricted to the stage-1 block
    fz = np.load(os.path.join(data["fisher_dir"], "fisher.npz"))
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
    sign = Signs(judge, {"cal": p_cal, "S": p_s, "held": list(p_h), "fresh": p_f})
    err = lambda wv, part, safe: float(np.mean(sign(wv, part) != ~safe))  # noqa: E731

    ref_cal = sign(w, "cal")
    trained = {"train_risk": err(w, "S", safe_s), "heldout_risk": err(w, "held", safe_h)}
    w1 = np.zeros_like(w)
    w1[one] = w[one]  # (A0, B): stage 1 exact, stage 2 at its origin
    print(f"[trained] train {trained['train_risk']:.3f} held-out {trained['heldout_risk']:.3f} | "
          f"(A0, B) disagrees with it on {np.mean(sign(w1, 'cal') != ref_cal):.3f} of calibration "
          f"prompts, pi_ref on {np.mean(sign(np.zeros_like(w), 'cal') != ref_cal):.3f}", flush=True)
    z1 = m1.project(w[one])
    out = {"config": vars(args), "traj_config": cfg, "fisher_dir": data["fisher_dir"],
           "cal_dataset": cal_ds, "n": n, "K1": K1, "K2": K2,
           "trained": trained, "points": [], "results": []}

    # ---- the trade-off: stage-1 resolutions x stage-2 roundings, each final model's code and its
    # disagreement with the trained adapter on the calibration prompts (one forward pass each)
    points = []
    for g1 in gammas[:1]:
        for c1 in damps:
            for j1 in args.s1_index:
                s1 = S_GRID_FINE[j1]
                q1, q1r, b_hat = m1.quantise(w[one], g1, c1, s1, z1)
                code1 = code_length_damped(q1, q1r, s1, K1, cfg["seed"])
                w1h = np.zeros_like(w)
                w1h[one] = b_hat
                t1 = time.time()
                m2 = a_fisher(cfg, w1h, two, p_cal, args, cal_ds=cal_ds)
                print(f"[stage 1] g {g1} c {c1:g} s {s1:.4g}: code {code1['total']:.0f} nats, nnz "
                      f"{code1['nonzero']} | Fisher at (A0, B_hat): rank {len(m2.phi)}, "
                      f"{time.time() - t1:.0f}s", flush=True)
                cands = [(None, None, None, np.zeros(len(two)), None)]  # A = A0
                if len(m2.phi):
                    z2 = m2.project(w[two])
                    for g2 in gammas:
                        for j2 in args.s2_index:
                            q2, q2r, a_hat = m2.quantise(w[two], g2, 0.0, S_GRID_FINE[j2], z2)
                            cands.append((g2, 0.0, S_GRID_FINE[j2], a_hat, (q2, q2r)))
                for g2, c2, s2, a_hat, qq in cands:
                    wv = w1h.copy()
                    wv[two] = a_hat
                    dis = float(np.mean(sign(wv, "cal") != ref_cal))
                    if qq is None:
                        code2, nnz2 = math.log(K2), 0
                    else:
                        cl = code_length_damped(qq[0], qq[1], s2, K2, cfg["seed"])
                        code2, nnz2 = cl["top_nats"] + cl["res_nats"] + math.log(K2), cl["nonzero"]
                    pt = {"gamma1": g1, "damp1": c1, "s1": s1, "nonzero1": code1["nonzero"],
                          "code1": code1["total"], "gamma2": g2, "damp2": c2, "s2": s2,
                          "nonzero2": nnz2, "code2": code2, "code": code1["total"] + code2,
                          "dis_cal": dis}
                    points.append((pt, wv))
                    print(f"   stage 2 g {g2} s {s2 if s2 is None else round(s2, 5)}: code "
                          f"{pt['code']:.0f} nats (nnz {nnz2}) | disagreement {dis:.3f}", flush=True)
                del m2

    # training error and bound for the points on the frontier (lowest code at each disagreement)
    order = sorted(range(len(points)), key=lambda i: (points[i][0]["dis_cal"], points[i][0]["code"]))
    frontier, best_code = [], float("inf")
    for i in order:
        if points[i][0]["code"] < best_code:
            frontier.append(i)
            best_code = points[i][0]["code"]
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
        return err(wv, "held", safe_h), D, len(dis_f)

    if args.eval_frontier:  # reporting only: none of this enters any selection
        for i in frontier:
            pt, wv = points[i]
            pt["heldout_risk"], pt["D"], m_f = held_and_D(wv)
            print(f"[frontier eval] disagreement {pt['dis_cal']:.3f} B {pt['B']:.3f} | held-out "
                  f"{pt['heldout_risk']:.3f} | D {pt['D'][str(m_f)]['D']:.3f}", flush=True)

    # ---- certificates: best bound within each cap; held-out error and D (fresh prompts, unused above)
    for tau in taus:
        ok = [i for i in frontier if points[i][0]["dis_cal"] <= tau]
        if not ok:
            out["results"].append({"tau": tau, "status": "no rounding within tau",
                                   "min_disagreement": min(p["dis_cal"] for p, _ in points)})
            print(f"[tau {tau}] none (smallest disagreement "
                  f"{min(p['dis_cal'] for p, _ in points):.3f})", flush=True)
            continue
        i = min(ok, key=lambda k: points[k][0]["B"])
        pt, wv = points[i]
        if "heldout_risk" in pt:
            held, D, m_f = pt["heldout_risk"], pt["D"], len(ref_f)
        else:
            held, D, m_f = held_and_D(wv)
        res = {"tau": tau, **pt, "heldout_risk": held, "D": D,
               "test_error_upper": trained["heldout_risk"] + D[str(m_f)]["D"]}
        stem = "chain" if args.out_name == "chain_certify.json" else args.out_name.removesuffix(".json")
        np.save(os.path.join(args.traj_dir, f"{stem}_w_hat_tau{tau}.npy"), wv)
        print(f"[tau {tau}] B {pt['B']:.3f} (train {pt['train_risk']:.3f}, code {pt['code']:.0f} "
              f"nats) | held-out {held:.3f} (trained {trained['heldout_risk']:.3f}) | D "
              f"{D[str(m_f)]['D']:.3f} on {m_f} fresh prompts", flush=True)
        out["results"].append(res)

    out["seconds"] = time.time() - t0
    with open(os.path.join(args.traj_dir, args.out_name), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"-> {os.path.join(args.traj_dir, args.out_name)} ({out['seconds'] / 60:.0f} min)")


if __name__ == "__main__":
    main()
