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
from preference.whitened import S_GRID, code_length, white_quantise, whiten_frame
from project_certify import setup_evaluation


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--epochs", default="final", help="Comma list of epochs, 'best' or 'final'.")
    p.add_argument("--ks", default=None, help="Comma list; default 16, 32, ..., u.")
    p.add_argument("--s_grid", default=None, help="Comma list of resolutions; default S_GRID.")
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
    ks = [int(k) for k in args.ks.split(",")] if args.ks else default_ks(u)
    ks = [k for k in ks if k <= u]
    s_grid = [float(s) for s in args.s_grid.split(",")] if args.s_grid else list(S_GRID)
    K = len(ks) * len(s_grid)
    print(f"[menu] u {u} | ks {ks} | s {[round(s, 4) for s in s_grid]} | K = {K} "
          f"(ln K = {math.log(K):.2f} nats)")

    evaluate, n_s, n_h = setup_evaluation(cfg, u, args.max_heldout, args.n_kl, args.batch_size)
    out_path = os.path.join(args.traj_dir, "whitened.json")
    result = {"config": vars(args), "traj_config": cfg, "u": u, "menu_size": K, "ks": ks,
              "s_grid": s_grid, "epochs": epochs, "n": n_s, "n_heldout": n_h, "rows": []}
    t0 = time.time()
    emp0, held0, _ = evaluate(np.zeros(u))
    result["pi_ref"] = {"train_risk": emp0, "heldout_risk": held0}
    print(f"[pi_ref] train {emp0:.3f} held-out {held0:.3f}  ({time.time() - t0:.0f}s per evaluation)")

    frames = {k: whiten_frame(F, k) for k in ks}
    for ep in epochs:
        w = ws[float(ep)]
        emp, held, kl = evaluate(w)
        result["rows"].append({"epoch": ep, "kind": "unquantised", "train_risk": emp,
                               "heldout_risk": held, "kl_true": kl, "half_wFw": 0.5 * float(w @ F @ w)})
        print(f"[epoch {ep:>4} unquantised] train {emp:.3f} held-out {held:.3f} KL {kl:.3f}")
        cache = {}
        for k in ks:
            Vk, root = frames[k]
            for s in s_grid:
                q, y, w_hat = white_quantise(w, Vk, root, s)
                key = w_hat.round(12).tobytes()
                if key not in cache:
                    cache[key] = evaluate(w_hat)
                emp, held, kl = cache[key]
                code = code_length(q, s, K, cfg["seed"])
                bound = occam_bound(emp, n_s, code["total"], args.delta)
                row = {"epoch": ep, "kind": "whitened", "k": k, "s": s, "train_risk": emp,
                       "heldout_risk": held, "kl_true": kl, "half_wFw": 0.5 * float(w_hat @ F @ w_hat),
                       "half_y2_kept": 0.5 * float(np.sum((s * q) ** 2)),
                       "half_y2_full": 0.5 * float(np.sum(y ** 2)), "code": code, "bound": bound}
                result["rows"].append(row)
                print(f"[epoch {ep:>4} k {k:>4} s {s:.4f}] nnz {code['nonzero']:4d} train {emp:.3f} "
                      f"held-out {held:.3f} KL {kl:.3f} | code {code['total']:7.1f} "
                      f"(KL term {code['kl_term']:.1f}) | bound {bound:.3f}")
                with open(out_path, "w") as f:
                    json.dump(result, f, indent=1)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[done] {len(result['rows'])} rows in {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
