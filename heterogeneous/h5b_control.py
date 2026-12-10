"""
H5b: is a BoN-induced shift disruptive because of its SIZE, or its DIRECTION?

H5 compared BoN shifts against random Dirichlet perturbations and found little
difference per unit of TV -- but the random arm had almost no samples above
TV 0.5, exactly where BoN operates. Two better controls, both exactly
TV-matched to the BoN arm by construction:

  permuted   BoN driven by a random PERMUTATION of the selector ranking.
             Identical distribution shape, hence identical TV, but the
             direction is uncorrelated with rbar. Isolates direction.

  antiBoN    BoN driven by -rbar (i.e. Worst-of-N on rbar). Same TV again,
             direction exactly reversed.

If all three flip at the same rate, the story is purely "N moves D a long way".
If the rbar-aligned arm differs, direction matters too.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))

from core import win_matrix, selection_policy, group_ids   # noqa: E402
from h5_tv_shift import tv, nbc, make_population, PEW_W, NOPT   # noqa: E402

OUT = os.path.join(HERE, "results")
NS = [2, 3, 4, 6, 8, 12, 16, 32]
NPOP = 1500


def main():
    D0 = np.ones(NOPT) / NOPT
    rng = np.random.default_rng(11)
    arms = ("bon", "permuted", "antibon")
    acc = {a: [] for a in arms}

    for s in range(NPOP):
        R, M = make_population(np.random.default_rng(s), rho=0.4, scale_spread=0.5)
        rbar = R @ PEW_W
        base = int(np.argmax(nbc(M, PEW_W, D0)))

        rankings = dict(
            bon=rbar,
            permuted=rng.permutation(np.argsort(np.argsort(rbar))).astype(float),
            antibon=-rbar,
        )
        for a in arms:
            gid, m = group_ids(rankings[a])
            for N in NS:
                D = selection_policy(D0, gid, m, N, "bon")
                acc[a].append((tv(D, D0),
                               int(np.argmax(nbc(M, PEW_W, D)) != base)))

    for a in arms:
        acc[a] = np.array(acc[a])

    print("=" * 78)
    print("H5b  SIZE OR DIRECTION?   (%d populations, TV-matched arms)" % NPOP)
    print("=" * 78)
    print("\n  %14s %22s %22s %22s"
          % ("TV bin", "BoN (on rbar)", "permuted selector", "anti-BoN"))
    bins = [0.0, .2, .35, .5, .65, .78, 1.01]
    out = {}
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        row, cells = "  [%.2f, %.2f)" % (lo, hi), {}
        for a in arms:
            d = acc[a]
            sel = d[(d[:, 0] >= lo) & (d[:, 0] < hi)]
            if len(sel) < 30:
                row += "%22s" % "-"
                continue
            p = sel[:, 1].mean()
            se = np.sqrt(p * (1 - p) / len(sel))
            cells[a] = dict(flip=float(p), se=float(se), n=int(len(sel)))
            row += "%16.1f%% (n=%d)" % (100 * p, len(sel))
        out["%.2f" % lo] = cells
        print(row)

    print("\n  overall flip rate, TV > 0.5:")
    for a in arms:
        d = acc[a]
        sel = d[d[:, 0] > 0.5]
        p = sel[:, 1].mean()
        print("    %-10s %5.1f%%  (n=%d, se=%.1f%%)"
              % (a, 100 * p, len(sel), 100 * np.sqrt(p * (1 - p) / len(sel))))

    f = os.path.join(OUT, "summary.json")
    S = json.load(open(f)) if os.path.exists(f) else {}
    S["H5b"] = out
    json.dump(S, open(f, "w"), indent=2, default=float)
    print("\n  written -> %s" % OUT)


if __name__ == "__main__":
    main()
