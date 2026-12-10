"""
H4e: can a designed selector exaggerate the rise-then-fall in pi*-agreement?

H4d showed the non-monotone bump is strongest for the pooled selector and
almost absent for Nash and max-min. This script searches for a selector that
makes it larger still.

The search space is narrower than it looks. `selection_policy` rebuilds the
Best-of-N map from `group_ids(rhat)`, so a selector enters ONLY through the
ordering it induces and its tie classes. Any strictly monotone reshaping of
rbar -- exponential tilting, calibration, log -- leaves the ordering unchanged
and is therefore the identical selector. The lever is the tie structure.

That lever acts directly on the two halves of the mechanism:

  rise   D_N drops low-rbar responses from the comparison pool, so the Borda
         compromise option loses its advantage. Driven by the ordering being
         aligned with rbar -- which is why Nash and max-min do not get it.
  fall   D_N collapses onto a single response and every comparison becomes
         "can you beat the champion", which ranks the rest almost arbitrarily.
         Driven by the top tie class being a singleton.

So tying the top K responses together should keep the rise and stall the fall:
D_N converges to pi_ref restricted to the top K rather than to a point mass.
Families swept below:

  pool        rank by rbar, no ties                       (the report's Fig. 4)
  topq Q      binary: top Q fraction by rbar tied, rest tied
  band b      b equal-count bands by rbar rank
  nash/maxmin/calibrated                                  (H4d, for reference)
  antipool    rank by -rbar                               (contrast)

Settings otherwise identical to h4c_robustness.py sweep A and to h4d.

Run:  .venv/Scripts/python.exe heterogeneous/h4e_designed_selector.py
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
HIGH = "--high" in sys.argv
if HIGH:
    NS = _NS_HIGH
NVALS = [32, 64, 128] if HIGH else [5, 8, 16, 32]
TAG = "h4e_designed_selector_highn" if HIGH else "h4e_designed_selector"
NREF = NVALS[-1]

TOPQ = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
BANDS = [2, 3, 4, 8]
DROP = [1, 2, 3]
PEAKQ = [0.6, 0.7, 0.8, 0.9]


def selector_specs():
    """name -> callable(R, w, p_ref, rbar, n) -> selector vector."""
    S = {"pool": lambda R, w, p, rb, n: rb,
         "antipool": lambda R, w, p, rb, n: -rb}
    for q in TOPQ:
        def f(R, w, p, rb, n, q=q):
            K = max(1, int(round(q * n)))
            rank = np.argsort(np.argsort(rb))        # 0 = worst
            return (rank >= n - K).astype(float)
        S["topq%.2f" % q] = f
    for b in BANDS:
        def f(R, w, p, rb, n, b=b):
            rank = np.argsort(np.argsort(rb))
            return np.floor(b * rank / n).astype(float)
        S["band%d" % b] = f
    # Aimed at DEEPENING the fall rather than raising the rise: keep the
    # ordering aligned with rbar early (so the rise survives) but arrange for
    # the eventual point mass to land somewhere other than y*.
    for m in DROP:
        def f(R, w, p, rb, n, m=m):
            rank = np.argsort(np.argsort(rb)).astype(float)
            top = rank >= n - m
            rank[top] = -1.0 - (n - 1 - rank[top])    # send the top m to the bottom
            return rank
        S["droptop%d" % m] = f
    for Q in PEAKQ:
        def f(R, w, p, rb, n, Q=Q):
            rank = np.argsort(np.argsort(rb)).astype(float) / max(n - 1, 1)
            return -np.abs(rank - Q)                  # concentrate on the Q-quantile
        S["peakq%.1f" % Q] = f
    for rule in ("nash", "maxmin", "calibrated"):
        S[rule] = lambda R, w, p, rb, n, rule=rule: aggregate_selector(R, w, p, rule)
    return S


def agreement_curves(n, names, U=3, rho=0.2, ss=0.8, alpha=2.0, seeds=SEEDS):
    specs = selector_specs()
    hit = {s: {N: np.empty(seeds, bool) for N in NS} for s in names}
    for k in range(seeds):
        inst = het_instance(n=n, U=U, rho=rho, scale_spread=ss, N=1,
                            seed=k, alpha=alpha)
        R, w, p_ref, rbar = inst.R, inst.w, inst.p_ref, inst.rbar
        star = int(np.argmax(rbar))
        MW = np.einsum("u,uij->ij", w,
                       np.stack([win_matrix(R[:, u]) for u in range(U)]))
        for s in names:
            gid, m = group_ids(specs[s](R, w, p_ref, rbar, n))
            for N in NS:
                D = selection_policy(p_ref, gid, m, N, "bon")
                hit[s][N][k] = int(np.argmax(MW @ D) == star)
    out = {}
    for s in names:
        base = hit[s][1].astype(float)
        cur = {}
        for N in NS:
            a = hit[s][N].astype(float)
            d = a - base
            cur[N] = dict(agree=100 * a.mean(),
                          paired=100 * d.mean(),
                          paired_sem=100 * d.std(ddof=1) / np.sqrt(seeds)
                          if N > 1 else 0.0)
        pN = max(NS, key=lambda N: cur[N]["agree"])
        cur["_peak_N"] = pN
        cur["_rise"] = cur[pN]["paired"]
        cur["_z"] = (cur[pN]["paired"] / cur[pN]["paired_sem"]
                     if cur[pN]["paired_sem"] > 0 else 0.0)
        cur["_fall"] = cur[pN]["agree"] - cur[NS[-1]]["agree"]
        cur["_swing"] = cur["_rise"] + cur["_fall"]
        out[s] = cur
    return out


def main():
    t0 = time.time()
    names = list(selector_specs())
    print("=" * 92)
    print("H4e  SEARCH FOR A SELECTOR THAT EXAGGERATES THE RISE-THEN-FALL")
    print("=" * 92)
    print("\n  |U|=3, rho=0.2, kappa=0.8, alpha=2, %d populations per cell" % SEEDS)
    print("  y* = argmax rbar throughout; only the selector's ordering/ties change\n")

    res = {}
    for n in NVALS:
        res[n] = agreement_curves(n, names)
        print("  n=%-3d done (%.0fs)" % (n, time.time() - t0))

    print("\n  %-14s %s" % ("", "  ".join("%-32s" % ("n=%d" % n) for n in NVALS[-2:])))
    print("  %-14s %s" % ("selector",
                          "  ".join("%6s %6s %6s %5s %5s"
                                    % ("base", "peak", "rise", "fall", "swing")
                                    for _ in NVALS[-2:])))
    # A genuine rise-then-fall needs an INTERIOR peak. Selectors that peak at
    # N=1 only decline, so their "fall" is not part of the pattern.
    interior = [s for s in names if res[NREF][s]["_peak_N"] > 1
                and res[NREF][s]["_rise"] > 1.0]
    order = sorted(names, key=lambda s: (-res[NREF][s]["_swing"]))
    for s in order:
        row = ""
        for n in NVALS[-2:]:
            c = res[n][s]
            row += "  %6.1f %6.1f %+6.2f %5.1f %5.1f" % (
                c[1]["agree"], c[c["_peak_N"]]["agree"], c["_rise"], c["_fall"],
                c["_swing"])
        print("  %-14s%s   (peak N=%d, z=%+.1f)"
              % (s, row, res[NREF][s]["_peak_N"], res[NREF][s]["_z"]))

    # panel 2: the strongest genuine rise-then-fall after pool
    # panel 3: the strongest rise WITHOUT a fall -- the contrast that shows the
    #          two halves of the mechanism are independently controllable
    cand = [s for s in interior if s != "pool"]
    best = max(cand, key=lambda s: res[NREF][s]["_swing"])
    flat = [s for s in cand if res[NREF][s]["_fall"] < 2.0 and s != best]
    norise = (max(flat, key=lambda s: res[NREF][s]["_rise"]) if flat
              else next(s for s in cand if s != best))
    panels = ["pool", best, norise]

    nice = {"pool": "pool  ($\\hat r = \\bar r$)", "antipool": "anti-pool",
            "nash": "Nash", "maxmin": "max-min", "calibrated": "pop (calibrated)"}
    for q in TOPQ:
        nice["topq%.2f" % q] = "top-%d%% tied" % int(round(100 * q))
    for b in BANDS:
        nice["band%d" % b] = "%d equal bands" % b
    for m in DROP:
        nice["droptop%d" % m] = "$\\bar r$ order, top-%d demoted" % m
    for Q in PEAKQ:
        nice["peakq%.1f" % Q] = "peak at %d%% quantile" % int(round(100 * Q))

    print("\n  plotting: %s" % ", ".join(panels))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 4.1),
                             sharey=True)
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    for ax, s in zip(axes, panels):
        for n, c in zip(NVALS, colors):
            ax.plot(NS, [res[n][s][N]["agree"] for N in NS], "-o", ms=3.5,
                    color=c, label="n=%d" % n)
        pN = res[NREF][s]["_peak_N"]
        ax.axvline(pN, color="#888", lw=.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("$N$  (inference-time budget)")
        ax.set_title("%s\n$n{=}%d$:  rise $%+.1f$ at $N{=}%d$,  fall $-%.1f$"
                     % (nice.get(s, s), NREF, res[NREF][s]["_rise"], pN,
                        res[NREF][s]["_fall"]), fontsize=9.5)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("% populations with $\\arg\\max c_N = y^\\ast$")
    axes[0].legend(fontsize=8, title="responses", title_fontsize=8)
    fig.tight_layout()
    path = os.path.join(OUT, TAG + ".png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    f = os.path.join(OUT, "summary.json")
    S = json.load(open(f)) if os.path.exists(f) else {}
    S["H4e_designed" + ("_highn" if HIGH else "")] = {
        str(n): {s: {"curve": {str(N): res[n][s][N]["agree"] for N in NS},
                     "peak_N": res[n][s]["_peak_N"],
                     "rise": res[n][s]["_rise"],
                     "z": res[n][s]["_z"],
                     "fall": res[n][s]["_fall"],
                     "swing": res[n][s]["_swing"]} for s in names}
        for n in NVALS}
    json.dump(S, open(f, "w"), indent=2, default=float)
    print("\n  done in %.0fs -> %s" % (time.time() - t0, path))


if __name__ == "__main__":
    main()
