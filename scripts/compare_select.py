"""Predicted selection (step 14, select.json) against the exhaustive menu search (step 12).

    python scripts/compare_select.py <trajectory dir>

Per run: the certified bound of the predicted pick vs the best bound of the full search, how well the
predicted training errors rank the exact ones over the menu, and what the top-3 predicted picks would
have given (from the exhaustive search's exact numbers for those entries).
"""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

TR = sys.argv[1]
for key in ("r2_n_4000", "r2_n_8000", "r4_n_4000", "r4_n_8000"):
    d = f"{TR}/loraxs_{key}_e6_s_1"
    try:
        sel = json.load(open(f"{d}/select.json"))
    except FileNotFoundError:
        print(f"{key}: no select.json yet")
        continue
    full = [r for r in json.load(open(f"{d}/whitened_v2.json"))["rows"] if r["kind"] == "whitened"]
    exact = {(r["gamma"], round(r["s"], 10)): r for r in full}
    pairs = [(r, exact[(r["gamma"], round(r["s"], 10))]) for r in sel["rows"]
             if (r["gamma"], round(r["s"], 10)) in exact]
    pt = np.array([p["pred_train"] for p, _ in pairs])
    et = np.array([e["train_risk"] for _, e in pairs])
    order = sorted(pairs, key=lambda pe: pe[0]["pred_bound"])
    best = min(e["bound"] for _, e in pairs)
    c = sel["certificate"]
    print(f"{key}: predicted pick {c['bound']:.4f} (g {c['gamma']}, s {c['s']:.4f}, nnz {c['nonzero']}) "
          f"vs exhaustive best {best:.4f} -> regret {c['bound'] - best:+.4f}")
    print(f"   top-3 predicted, exact bounds: {[round(e['bound'], 4) for _, e in order[:3]]}"
          f" | best of top-3 regret {min(e['bound'] for _, e in order[:3]) - best:+.4f}")
    print(f"   predicted vs exact training error over {len(pairs)} entries: Spearman "
          f"{spearmanr(pt, et)[0]:.3f}, mean abs error {np.mean(np.abs(pt - et)):.4f}, "
          f"at w (linearisation, fp32) {sel['train_risk_at_w_linearisation']:.4f}")
    print(f"   time: gradients {sel['seconds']['gradients']:.0f}s, exact {sel['seconds']['exact']:.0f}s")
