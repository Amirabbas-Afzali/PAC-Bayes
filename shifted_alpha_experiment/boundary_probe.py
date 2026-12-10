"""
Offset-boundary probe (spec section 4: "Extend alpha or offset boundaries if
frontier improvements persist there").

The main run found a nondominated pair sitting at the largest searched offset
in a large fraction of instances. This script asks whether that is an unmet
search boundary or a structural limit, by re-running the frontier with the
offset grid extended to 10, 30, 100 and the alpha grid extended to 128, 256.

    python shifted_alpha_experiment/boundary_probe.py
"""

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_shifted import make_instance, search_instance                  # noqa: E402
from shifted_core import (BUDGETS, OFFSETS, TAUS, ShiftedInstance,      # noqa: E402
                          alpha_grid, frontier_F)

RES = os.path.join(HERE, "results")
NINST = 60
EXT_OFFSETS = OFFSETS + [10.0, 30.0, 100.0]
EXT_ALPHA_EXTRA = [128.0, 256.0]


def frontiers(rec, restrict_offsets=None, restrict_alpha_max=None):
    keys = [k for k in rec
            if (restrict_offsets is None or k[1] in restrict_offsets)
            and (restrict_alpha_max is None or k[0] <= restrict_alpha_max)]
    out = {}
    for N in BUDGETS[1:]:
        M = np.array([rec[k][N][0] for k in keys])
        L = np.array([rec[k][N][1] for k in keys])
        out[N] = frontier_F(M, L)
    return out


def main():
    base_a = alpha_grid()
    ext_a = np.sort(np.append(base_a, EXT_ALPHA_EXTRA))
    rows = []
    t0 = time.time()
    for setting in ("A", "B"):
        for i in range(NINST):
            R, w, p = make_instance(setting, "primary", i)
            inst = ShiftedInstance(R, w, p)
            rec, _ = search_instance(inst, ext_a, EXT_OFFSETS)
            base = frontiers(rec, set(OFFSETS), float(base_a.max()))
            ext = frontiers(rec)
            for N in BUDGETS[1:]:
                m = np.isfinite(base[N]) & np.isfinite(ext[N])
                gain = ext[N][m] - base[N][m]
                rows.append(dict(setting=setting, instance_id=i, N=N,
                                 max_gain=float(gain.max()) if gain.size else np.nan,
                                 mean_gain=float(gain.mean()) if gain.size else np.nan,
                                 n_thresholds=int(m.sum()),
                                 n_newly_feasible=int((np.isfinite(ext[N])
                                                       & ~np.isfinite(base[N])).sum())))
        print("  setting %s done (%.0fs)" % (setting, time.time() - t0))

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "boundary_probe.csv"), index=False)
    print("\nOFFSET/ALPHA BOUNDARY PROBE  (%d instances per setting)" % NINST)
    print("  offsets extended to %s, alpha extended to %g"
          % (EXT_OFFSETS[-3:], ext_a.max()))
    print("\n  mean of per-instance MAX frontier gain from the extension:")
    print(d.pivot_table(index="setting", columns="N",
                        values="max_gain").round(6).to_string())
    print("\n  fraction of instance-budget cells with any gain > 1e-4:")
    print(d.assign(hit=d.max_gain > 1e-4)
           .pivot_table(index="setting", columns="N", values="hit")
           .round(3).to_string())
    print("\n  thresholds made newly feasible by the extension (total): %d"
          % int(d.n_newly_feasible.sum()))
    print("\n  largest single gain anywhere: %.3e" % d.max_gain.max())


if __name__ == "__main__":
    main()
