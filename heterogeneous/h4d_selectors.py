"""
H4d: does the pi*-agreement pattern of Figure 4 (left) depend on the selector?

Figure 4 (left) of the report sweeps the number of responses n and plots, against
the inference budget N, the fraction of populations whose NBC winner under
D_N = pi_ref^BoN(N) coincides with the average-reward winner y* = argmax rbar.
It uses the pooled selector rhat = rbar throughout.

This script repeats that sweep for the two fair selectors of H3 -- Nash and
max-min -- with the pooled selector retained as a baseline panel. Only rhat
changes: the rewards R, the weights w, the reference policy pi_ref and the
benchmark y* = argmax rbar are identical across panels (same seeds), so any
difference is caused by the selector alone.

Settings are those of h4c_robustness.py sweep A, unchanged:
  n in {5, 8, 16, 32}, |U| = 3, rho = 0.2, kappa = 0.8, alpha = 2.0,
  N in {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64}, 1500 populations per curve.

Run:  .venv/Scripts/python.exe heterogeneous/h4d_selectors.py
"""

import json
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))

from core import win_matrix, selection_policy, group_ids   # noqa: E402
from het_core import aggregate_selector                    # noqa: E402
from het_instances import het_instance                     # noqa: E402

OUT = os.path.join(HERE, "results")
NS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
# large response sets peak late; extend the grid so the fall is not truncated
_NS_HIGH = NS + [96, 128, 192, 256]
SEEDS = 1500
# `--high` repeats the same sweep on larger response sets. The bump grows with
# n and its peak moves right, so the pattern is clearest there.
HIGH = "--high" in sys.argv
if HIGH:
    NS = _NS_HIGH
NVALS = [32, 64, 128, 256] if HIGH else [5, 8, 16, 32]
TAG = "h4d_selectors_highn" if HIGH else "h4d_selectors"
SELECTORS = ["mean", "nash", "maxmin", "calibrated"]
PANELS = ["mean", "nash", "maxmin"]          # calibrated goes to JSON only
NICE = {"mean": "pool  ($\\hat r = \\bar r$)",
        "nash": "Nash",
        "maxmin": "max-min",
        "calibrated": "pop (calibrated)"}


def agreement_curves(n, U=3, rho=0.2, ss=0.8, alpha=2.0, seeds=SEEDS):
    """For each selector, the fraction of populations with argmax c_N == y*."""
    hit = {s: {N: np.empty(seeds, bool) for N in NS} for s in SELECTORS}
    for k in range(seeds):
        inst = het_instance(n=n, U=U, rho=rho, scale_spread=ss, N=1,
                            seed=k, alpha=alpha)
        R, w, p_ref = inst.R, inst.w, inst.p_ref
        star = int(np.argmax(inst.rbar))
        # population-weighted win matrix: c_N = MW @ D_N
        M = np.stack([win_matrix(R[:, u]) for u in range(U)])
        MW = np.einsum("u,uij->ij", w, M)
        for s in SELECTORS:
            gid, m = group_ids(aggregate_selector(R, w, p_ref, s))
            for N in NS:
                D = selection_policy(p_ref, gid, m, N, "bon")
                hit[s][N][k] = int(np.argmax(MW @ D) == star)
    out = {}
    for s in SELECTORS:
        base = hit[s][1]
        cur = {}
        for N in NS:
            a = hit[s][N].astype(float)
            d = a - base.astype(float)            # paired against this selector's N=1
            cur[N] = dict(
                agree=100 * a.mean(),
                sem=100 * a.std(ddof=1) / np.sqrt(seeds),
                paired=100 * d.mean(),
                paired_sem=100 * d.std(ddof=1) / np.sqrt(seeds) if N > 1 else 0.0,
            )
        out[s] = cur
    return out


def main():
    t0 = time.time()
    print("=" * 86)
    print("H4d  FIGURE 4 (LEFT) REPEATED FOR THE OTHER SELECTORS")
    print("=" * 86)
    print("\n  identical settings: |U|=3, rho=0.2, kappa=0.8, alpha=2, %d populations/curve"
          % SEEDS)
    print("  only rhat changes; y* = argmax rbar is the same benchmark throughout\n")

    res = {}
    for n in NVALS:
        res[n] = agreement_curves(n)
        print("  n=%-3d done  (%.0fs elapsed)" % (n, time.time() - t0))

    for s in SELECTORS:
        print("\n  selector: %s" % s)
        print("    %4s" % "n", "".join("%7d" % N for N in NS))
        for n in NVALS:
            row = "".join("%7.1f" % res[n][s][N]["agree"] for N in NS)
            print("    %4d%s" % (n, row))
        print("    %-6s" % "peak", end="")
        for n in NVALS:
            c = res[n][s]
            pN = max(NS, key=lambda N: c[N]["agree"])
            d = c[pN]["paired"]
            se = c[pN]["paired_sem"]
            print("  n=%d: N=%d, %+.2f pts (z=%+.1f)"
                  % (n, pN, d, d / se if se > 0 else 0.0), end="")
        print()

    fig, axes = plt.subplots(1, len(PANELS), figsize=(4.0 * len(PANELS), 4.1),
                             sharey=True)
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    for ax, s in zip(axes, PANELS):
        for n, c in zip(NVALS, colors):
            y = [res[n][s][N]["agree"] for N in NS]
            ax.plot(NS, y, "-o", ms=3.5, color=c, label="n=%d" % n)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("$N$  (inference-time budget)")
        ax.set_title(NICE[s], fontsize=10)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("% populations with $\\arg\\max c_N = y^\\ast$")
    axes[0].legend(fontsize=8, title="responses", title_fontsize=8)
    fig.tight_layout()
    path = os.path.join(OUT, TAG + ".png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    f = os.path.join(OUT, "summary.json")
    S = json.load(open(f)) if os.path.exists(f) else {}
    S["H4d_selectors" + ("_highn" if HIGH else "")] = {str(n): {s: {str(N): v for N, v in c.items()}
                                   for s, c in res[n].items()} for n in NVALS}
    json.dump(S, open(f, "w"), indent=2, default=float)
    print("\n  done in %.0fs -> %s" % (time.time() - t0, path))


if __name__ == "__main__":
    main()
