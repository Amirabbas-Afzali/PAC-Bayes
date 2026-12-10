"""
Is the nonzero homogeneous transfer loss really finite-n discretization?

At rho=1, kappa=0 all types coincide, so the population is homogeneous and
InfAlign Thm. 2 predicts zero transfer loss. We measure 0.0206 mean / 0.1235
worst at n=14. The paper attributes this to finite-n discretization: Thm. 2
rests on their Lemma 4 (C ~ Unif[0,1] under pi_ref), which holds only in the
continuous limit. Discretely each population's C takes n irregularly spaced
values set by its own pi_ref, so Phi must be interpolated onto a foreign grid.

That attribution was asserted, not tested. If it is right, the loss must decay
towards 0 as n grows. Two competing explanations are also checked:

  interior   recompute the loss over the middle of the KL range only, to see
             whether the max is an endpoint/interpolation artifact
  clamped    fraction of target C values falling outside the donor's C range,
             where Phi_A is held flat rather than interpolated

Run:  .venv/Scripts/python.exe heterogeneous/h1_discretization.py
"""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))

from core import kl                                    # noqa: E402
from optimize import solve_unrestricted                # noqa: E402
from het_instances import het_instance                 # noqa: E402

OUT = os.path.join(HERE, "results")
BETAS = np.geomspace(0.01, 0.8, 10)
N, NPOP, NRES = 8, 6, 16
NS = [14, 28, 56, 112]


def phi_from(inst, p, beta):
    R = beta * np.log(p / inst.p_ref)
    R -= inst.p_ref @ R
    o = np.argsort(inst.C_bar)
    return inst.C_bar[o], R[o]


def apply_phi(inst, xs, ys, beta):
    R = np.interp(inst.C_bar, xs, ys)
    th = np.log(inst.p_ref) + R / beta
    th -= th.max()
    e = np.exp(th)
    return e / e.sum()


def matched(own, other, trim=0.0):
    """Max vertical deficit at matched KL. trim>0 drops that fraction of the
    overlapping KL range from each end."""
    ka, fa = own[:, 0], own[:, 1]
    o = np.argsort(ka)
    ka, fa = ka[o], fa[o]
    kb, fb = other[:, 0], other[:, 1]
    lo, hi = max(ka.min(), kb.min()), min(ka.max(), kb.max())
    if trim > 0:
        span = hi - lo
        lo, hi = lo + trim * span, hi - trim * span
    m = (kb >= lo) & (kb <= hi)
    if m.sum() == 0:
        return 0.0
    return float(np.max(np.interp(kb[m], ka, fa) - fb[m]))


def run(n):
    pops = [het_instance(n=n, U=3, rho=1.0, scale_spread=0.0, N=N, seed=s)
            for s in range(NPOP)]
    phis, owns = {}, {}
    for i, inst in enumerate(pops):
        d, own, warm = {}, [], []
        for beta in sorted(BETAS, reverse=True):
            p, _, _ = solve_unrestricted(inst, beta, NRES, seed_policies=warm)
            warm = [p]
            d[beta] = phi_from(inst, p, beta)
            own.append((kl(p, inst.p_ref), inst.win_rate(p)))
        phis[i], owns[i] = d, np.array(own)

    full, interior, clamp = [], [], []
    for j, target in enumerate(pops):
        for i in range(NPOP):
            if i == j:
                continue
            tr = []
            for beta in sorted(BETAS, reverse=True):
                xs, ys = phis[i][beta]
                q = apply_phi(target, xs, ys, beta)
                tr.append((kl(q, target.p_ref), target.win_rate(q)))
            tr = np.array(tr)
            full.append(matched(owns[j], tr, trim=0.0))
            interior.append(matched(owns[j], tr, trim=0.15))
            xs, _ = phis[i][BETAS[0]]
            c = target.C_bar
            clamp.append(float(np.mean((c < xs.min()) | (c > xs.max()))))
    return (np.array(full), np.array(interior), np.array(clamp))


if __name__ == "__main__":
    t0 = time.time()
    print("=" * 78)
    print("H1-D  IS THE HOMOGENEOUS TRANSFER LOSS FINITE-n DISCRETIZATION?")
    print("=" * 78)
    print("\n  rho=1, kappa=0 (types identical). Thm. 2 predicts 0.")
    print("  %d populations, %d ordered pairs per n.\n" % (NPOP, NPOP * (NPOP - 1)))
    print("  %5s %10s %10s %10s %12s %10s"
          % ("n", "mean", "median", "worst", "worst(int.)", "clamped"))
    res = {}
    for n in NS:
        f, it, cl = run(n)
        res[n] = dict(mean=float(f.mean()), median=float(np.median(f)),
                      worst=float(f.max()), worst_interior=float(it.max()),
                      mean_interior=float(it.mean()), clamped=float(cl.mean()))
        print("  %5d %10.5f %10.2e %10.5f %12.5f %9.1f%%"
              % (n, f.mean(), np.median(f), f.max(), it.max(), 100 * cl.mean()))

    print("\n  ratios relative to n=%d (pure discretization should decay):" % NS[0])
    b = res[NS[0]]
    for n in NS:
        print("    n=%-4d mean x%.2f   worst x%.2f"
              % (n, res[n]["mean"] / b["mean"], res[n]["worst"] / b["worst"]))

    f = os.path.join(OUT, "summary.json")
    S = json.load(open(f)) if os.path.exists(f) else {}
    S["H1_discretization"] = {str(k): v for k, v in res.items()}
    json.dump(S, open(f, "w"), indent=2, default=float)
    print("\n  done in %.0fs -> %s" % (time.time() - t0, OUT))
