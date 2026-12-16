"""Certify adapters coded in Fisher-whitened coordinates, where length is behavioural divergence.

    uv run python src/white_certify.py \\
        --traj_dir experiments/<dataset>/<model>/trajectory/loraxs_r2_n_8000_e6_s_1 --epochs final

For each chosen epoch and each (k, s) of a menu fixed in advance (k: top Fisher directions kept,
s: behavioural resolution), builds w_hat from the whitened coordinates rounded to resolution s
(preference.whitened), measures its 0-1 error on S and held-out pool examples and its true KL to
pi_ref, and certifies it with the kl Occam bound; the code pays ln(menu size), the seed, and the
exact (eps, pi0)-mixture code of the integers. Configurations giving the same integers share one
evaluation. Writes <traj_dir>/whitened.json, rewritten after every configuration.
"""

import argparse
import json
import math
import os
import time

import numpy as np
from transformers import set_seed

from preference.occam import occam_bound
from preference.whitened import (GAMMAS, S_GRID, S_GRID_FINE, code_length, code_length_v2,
                                 white_quantise, whiten_frame)
from project_certify import setup_evaluation


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--epochs", default="final", help="Comma list of epochs, 'best' or 'final'.")
    p.add_argument("--ks", default=None, help="Comma list; default 16, 32, ..., u.")
    p.add_argument("--s_grid", default=None, help="Comma list of resolutions; default S_GRID.")
    p.add_argument("--v2", action="store_true",
                   help="Metric family (gammas), fine resolution grid, rank-ordered prior, no k cut.")
    p.add_argument("--gammas", default=None, help="Comma list; v2 default 0.5,0.375,0.25.")
    p.add_argument("--max_code", type=float, default=3000.0,
                   help="Skip evaluating configurations whose code exceeds this (nats): their "
                        "bound cannot be competitive. They stay in the menu (paid in ln K).")
    p.add_argument("--max_heldout", type=int, default=2000)
    p.add_argument("--n_kl", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--delta", type=float, default=0.05)
    return p.parse_args()


def default_ks(u: int) -> list[int]:
    return [k for k in (16, 32, 64, 128, 256, 512, 1024) if k < u] + [u]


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
    ks = [int(k) for k in args.ks.split(",")] if args.ks else ([u] if args.v2 else default_ks(u))
    ks = [k for k in ks if k <= u]
    s_grid = ([float(s) for s in args.s_grid.split(",")] if args.s_grid
              else list(S_GRID_FINE if args.v2 else S_GRID))
    gammas = ([float(g) for g in args.gammas.split(",")] if args.gammas
              else (list(GAMMAS) if args.v2 else [0.5]))
    coder = code_length_v2 if args.v2 else code_length
    K = len(ks) * len(s_grid) * len(gammas)
    print(f"[menu] u {u} | ks {ks} | gammas {gammas} | {len(s_grid)} resolutions "
          f"{s_grid[0]:.4g}..{s_grid[-1]:.4g} | K = {K} (ln K = {math.log(K):.2f} nats)"
          f"{' | v2 code' if args.v2 else ''}")

    evaluate, n_s, n_h = setup_evaluation(cfg, u, args.max_heldout, args.n_kl, args.batch_size)
    out_path = os.path.join(args.traj_dir, "whitened_v2.json" if args.v2 else "whitened.json")
    result = {"config": vars(args), "traj_config": cfg, "u": u, "menu_size": K, "ks": ks,
              "s_grid": s_grid, "gammas": gammas, "v2": args.v2, "epochs": epochs, "n": n_s, "n_heldout": n_h, "rows": []}
    t0 = time.time()
    emp0, held0, _ = evaluate(np.zeros(u))
    result["pi_ref"] = {"train_risk": emp0, "heldout_risk": held0}
    print(f"[pi_ref] train {emp0:.3f} held-out {held0:.3f}  ({time.time() - t0:.0f}s per evaluation)")

    frames = {(k, g): whiten_frame(F, k, g) for k in ks for g in gammas}
    for ep in epochs:
        w = ws[float(ep)]
        emp, held, kl = evaluate(w)
        result["rows"].append({"epoch": ep, "kind": "unquantised", "train_risk": emp,
                               "heldout_risk": held, "kl_true": kl, "half_wFw": 0.5 * float(w @ F @ w)})
        print(f"[epoch {ep:>4} unquantised] train {emp:.3f} held-out {held:.3f} KL {kl:.3f}")
        cache, skipped = {}, 0
        for g in gammas:
            for k in ks:
                Vk, root = frames[(k, g)]
                for s in s_grid:
                    q, y, w_hat = white_quantise(w, Vk, root, s)
                    code = coder(q, s, K, cfg["seed"])
                    if code["total"] > args.max_code:
                        skipped += 1
                        continue
                    key = w_hat.round(12).tobytes()
                    if key not in cache:
                        cache[key] = evaluate(w_hat)
                    emp, held, kl = cache[key]
                    bound = occam_bound(emp, n_s, code["total"], args.delta)
                    row = {"epoch": ep, "kind": "whitened", "gamma": g, "k": k, "s": s,
                           "train_risk": emp, "heldout_risk": held, "kl_true": kl,
                           "half_wFw": 0.5 * float(w_hat @ F @ w_hat),
                           "half_y2_kept": 0.5 * float(np.sum((s * q) ** 2)),
                           "half_y2_full": 0.5 * float(np.sum(y ** 2)), "code": code, "bound": bound}
                    result["rows"].append(row)
                    print(f"[epoch {ep:>4} g {g:.3f} k {k:>4} s {s:.4f}] nnz {code['nonzero']:4d} "
                          f"train {emp:.3f} held-out {held:.3f} KL {kl:.3f} | code {code['total']:7.1f} "
                          f"(KL term {code['kl_term']:.1f}) | bound {bound:.3f}")
                    with open(out_path, "w") as f:
                        json.dump(result, f, indent=1)
        result.setdefault("skipped", {})[str(ep)] = skipped
        print(f"[epoch {ep:>4}] {len(cache)} evaluations, {skipped} configurations skipped "
              f"(code > {args.max_code:.0f} nats)")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[done] {len(result['rows'])} rows in {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
