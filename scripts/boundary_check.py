"""Does predicted selection still pick well with gradients for near-boundary examples only?

    PYTHONPATH=src uv run python scripts/boundary_check.py \\
        experiments/Aegis-AI-Content-Safety-Dataset-2.0/Llama-Guard-3-1B/trajectory

CPU only (login node is fine). For each step-14 run (select.json + grads_S.npz + whitened_v2.json),
recomputes the 99 predicted training errors keeping gradients only for the fraction f of training
examples with the smallest margin |l_i| (the others are assumed not to flip), and reports:
  - the pick (best predicted bound) and its exact bound, from step 12's exhaustive search;
  - the share of the full prediction's flips that fall inside the subset, per menu entry;
  - an adaptive rule: per entry, grow f until max_i |g_i^T delta| over the subset is below the
    subset's margin cut-off (largest |l_i| in it); report the fraction each entry needs.
Writes <run>/boundary_check.json.
"""
import json
import os
import sys

import numpy as np

from preference.occam import occam_bound
from preference.whitened import code_length_v2, white_quantise, whiten_frame

FRACS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
RUNS = ("loraxs_r2_n_4000_e6_s_1", "loraxs_r2_n_8000_e6_s_1",
        "loraxs_r4_n_4000_e6_s_1", "loraxs_r4_n_8000_e6_s_1")


def main(tr):
    for run in RUNS:
        d = os.path.join(tr, run)
        if not os.path.exists(os.path.join(d, "grads_S.npz")):
            print(f"{run}: no grads_S.npz")
            continue
        sel = json.load(open(os.path.join(d, "select.json")))
        traj = json.load(open(os.path.join(d, "trajectory.json")))
        F = np.load(os.path.join(traj["fisher_dir"], "fisher.npz"))["F"]
        sv = np.load(os.path.join(d, "w.npz"))
        w = np.asarray(sv["w"][int(np.argmax(sv["epoch"]))], np.float64)
        g = np.load(os.path.join(d, "grads_S.npz"))
        G, l, safe = g["G"].astype(np.float64), g["l"], g["safe"]
        exact = {(r["gamma"], round(r["s"], 10)): r
                 for r in json.load(open(os.path.join(d, "whitened_v2.json")))["rows"]
                 if r["kind"] == "whitened"}
        n, u = G.shape
        K = sel["menu_size"]
        seed = traj["config"]["seed"]
        order = np.argsort(np.abs(l))                    # closest to the boundary first
        base_wrong = (l <= 0) != safe                     # errors if nothing flips
        frames = {gm: whiten_frame(F, u, gm) for gm in sel["gammas"]}

        entries = []
        for gm in sel["gammas"]:
            Vk, root = frames[gm]
            for s in sel["s_grid"]:
                q, _, w_hat = white_quantise(w, Vk, root, s)
                code = code_length_v2(q, s, K, seed)["total"]
                dl = G @ (w_hat - w)                      # predicted log-odds change, all examples
                flips = np.sign(l + dl) != np.sign(l)
                entries.append({"gamma": gm, "s": s, "code": code, "dl": dl, "flips": flips})

        out = {"n": n, "fracs": FRACS, "by_frac": {}, "adaptive": []}
        for f in FRACS:
            m = max(1, int(round(f * n)))
            sub = order[:m]
            preds = []
            for e in entries:
                wrong = base_wrong.copy()
                l_new = l[sub] + e["dl"][sub]
                wrong[sub] = (l_new <= 0) != safe[sub]
                r = float(wrong.mean())
                captured = (float(e["flips"][sub].sum() / e["flips"].sum())
                            if e["flips"].sum() else 1.0)
                preds.append((occam_bound(r, n, e["code"], 0.05), r, captured, e))
            best = min(preds, key=lambda p: p[0])
            ex = exact.get((best[3]["gamma"], round(best[3]["s"], 10)))
            caps = np.array([p[2] for p in preds])
            out["by_frac"][str(f)] = {
                "pick_gamma": best[3]["gamma"], "pick_s": best[3]["s"],
                "pick_pred_bound": best[0], "pick_exact_bound": ex["bound"] if ex else None,
                "flips_captured_median": float(np.median(caps)), "flips_captured_min": float(caps.min())}

        # adaptive: smallest fraction whose margin cut-off exceeds every predicted change in it
        for e in entries:
            need = 1.0
            for f in FRACS:
                m = max(1, int(round(f * n)))
                sub = order[:m]
                if np.abs(e["dl"][sub]).max() < np.abs(l[order[m - 1]]) or f == 1.0:
                    need = f
                    break
            out["adaptive"].append({"gamma": e["gamma"], "s": e["s"], "frac": need,
                                    "n_flips": int(e["flips"].sum())})

        best_ex = min(r["bound"] for r in exact.values())
        full_pick = out["by_frac"]["1.0"]["pick_exact_bound"]
        print(f"\n{run}: n {n} | full search best {best_ex:.4f} | full-gradient pick {full_pick:.4f}")
        for f in FRACS:
            b = out["by_frac"][str(f)]
            eb = b["pick_exact_bound"]
            print(f"  f {f:>4}: pick g {b['pick_gamma']} s {b['pick_s']:.4f} -> exact "
                  f"{eb if eb is None else round(eb, 4)} | flips captured median "
                  f"{b['flips_captured_median']:.3f}, min {b['flips_captured_min']:.3f}")
        fr = np.array([a["frac"] for a in out["adaptive"]])
        print(f"  adaptive fraction over the {len(fr)} entries: median {np.median(fr)}, max {fr.max()}, "
              f"share needing <= 0.2: {np.mean(fr <= 0.2):.2f}")
        with open(os.path.join(d, "boundary_check.json"), "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
