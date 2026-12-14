"""Recompute a trajectory's certificates from its saved w's, e.g. after the code-length bound improved.

    uv run python src/recertify_trajectory.py --traj_dir experiments/<...>/trajectory/<run>

Reads trajectory.json (risks, n, bits, seed, the Fisher it used) and w.npz (every recorded w),
re-quantises each w exactly as train_trajectory.py did and recomputes every code and bound. Risks
are not re-measured: quantisation is deterministic, so the evaluated adapter is the same (checked
by its scale). Writes trajectory.json in place, the old one kept as trajectory.prev.json.
"""

import argparse
import json
import os
import shutil

import numpy as np

from preference.single_scale import certificates, quantise


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dir", required=True)
    p.add_argument("--fisher_dir", default=None, help="Default: the one the run used.")
    args = p.parse_args()

    path = os.path.join(args.traj_dir, "trajectory.json")
    with open(path) as f:
        traj = json.load(f)
    cfg = traj["config"]
    F = np.load(os.path.join(args.fisher_dir or traj["fisher_dir"], "fisher.npz"))["F"]
    saved = np.load(os.path.join(args.traj_dir, "w.npz"))
    ws = {float(e): w for e, w in zip(saved["epoch"], saved["w"])}

    rows = []
    for r in traj["rows"]:
        q, c = quantise(ws[float(r["epoch"])], r["bits"])
        if abs(c - r["scale"]) > 1e-12 * max(1.0, abs(c)):
            raise SystemExit(f"epoch {r['epoch']}: scale {c} differs from the evaluated {r['scale']}")
        cert = certificates(q, c, r["bits"], F, r["train_risk"], r["n"], cfg["delta"], cfg["seed"])
        rows.append({**r, **cert})
    shutil.copy(path, os.path.join(args.traj_dir, "trajectory.prev.json"))
    with open(path, "w") as f:
        json.dump({**traj, "rows": rows}, f, indent=2)
    for r in rows:
        b = {k: v["bound"] for k, v in r["codes"].items()}
        print(f"epoch {r['epoch']:>5} {r['bits']}-bit: KL {r['kl_true']:.4f} train {r['train_risk']:.3f} "
              f"held-out {r['heldout_risk']:.3f} | " + " ".join(f"{k} {v:.3f}" for k, v in b.items()))


if __name__ == "__main__":
    main()
