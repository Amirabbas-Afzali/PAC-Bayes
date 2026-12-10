"""
H4c: is the non-monotone bump in pi*-agreement at N=2 real, and general?

H4b (n=8, |U|=3, rho=0.2, kappa=0.8) found agreement with the argmax of rbar
RISING from 68.2% at N=1 to 71.2% at N=2 before falling to 63.2% at N=64.
That is counterintuitive: more inference compute should not first improve
alignment with the utilitarian target.

Candidate mechanism. At N=1 the alternatives pool is pi_ref and NBC suffers
Borda distortion, favouring compromise options. Mild BoN concentrates the pool
towards high-rbar responses, so comparisons become more discriminating in the
rbar direction and agreement improves. At large N the pool collapses onto
essentially the single top-rbar response; NBC then measures "can you beat the
best?", which is near-zero for everything else and ranks the field almost
arbitrarily, so agreement decays.

That mechanism makes a sharp prediction: the peak should move to LARGER N when
there are more responses, because a bigger pool takes longer to collapse. This
script tests that, and checks whether the bump survives changes to the number
of types, the heterogeneity knobs, and the concentration of pi_ref.

Run:  .venv/Scripts/python.exe heterogeneous/h4c_robustness.py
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

from h4_borda_drift import nbc_under_bon          # noqa: E402
from het_instances import het_instance            # noqa: E402

OUT = os.path.join(HERE, "results")
NS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
SEEDS = 1500


def agreement(n=8, U=3, rho=0.2, ss=0.8, alpha=2.0, seeds=SEEDS):
    """% of populations where argmax NBC_{pi_ref^BoN(N)} == argmax rbar."""
    hit = {N: [] for N in NS}
    for s in range(seeds):
        inst = het_instance(n=n, U=U, rho=rho, scale_spread=ss, N=1,
                            seed=s, alpha=alpha)
        star = int(np.argmax(inst.rbar))
        for N in NS:
            c = nbc_under_bon(inst.R, inst.w, inst.p_ref, inst.rbar, N)
            hit[N].append(int(np.argmax(c) == star))
    out = {}
    for N in NS:
        a = np.array(hit[N], float)
        out[N] = (100 * a.mean(), 100 * a.std(ddof=1) / np.sqrt(len(a)))
    return out


def show(tag, res):
    base, sb = res[1]
    peak_N = max(NS, key=lambda N: res[N][0])
    pk, sp = res[peak_N]
    d = pk - base
    se = np.sqrt(sb ** 2 + sp ** 2)          # conservative: ignores pairing
    print("  %-34s N=1 %5.1f%%   peak N=%-3d %5.1f%%   bump %+5.2f (%.1f se)"
          % (tag, base, peak_N, pk, d, d / se if se > 0 else 0))
    return dict(base=base, peak_N=peak_N, peak=pk, bump=d,
                z=float(d / se) if se > 0 else 0.0,
                curve={str(N): res[N][0] for N in NS},
                sem={str(N): res[N][1] for N in NS})


def main():
    t0 = time.time()
    print("=" * 84)
    print("H4c  IS THE N=2 BUMP IN pi*-AGREEMENT REAL?   (%d populations/cell)"
          % SEEDS)
    print("=" * 84)
    R = {}

    print("\n  A. baseline and number of responses  (prediction: peak moves right with n)\n")
    for n in (5, 8, 16, 32):
        R["n=%d" % n] = show("n=%d, U=3, rho=.2, kap=.8" % n, agreement(n=n))

    print("\n  B. number of user types\n")
    for U in (2, 3, 5, 8):
        R["U=%d" % U] = show("U=%d, n=8" % U, agreement(U=U))

    print("\n  C. heterogeneity knobs\n")
    for rho, ss in ((1.0, 0.0), (0.7, 0.4), (0.4, 0.0), (0.2, 0.0), (0.2, 0.8)):
        R["rho=%.1f,k=%.1f" % (rho, ss)] = show(
            "rho=%.1f, kappa=%.1f" % (rho, ss), agreement(rho=rho, ss=ss))

    print("\n  D. concentration of pi_ref  (alpha small = spiky reference)\n")
    for a in (0.3, 1.0, 2.0, 8.0):
        R["alpha=%.1f" % a] = show("alpha=%.1f" % a, agreement(alpha=a))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for k in ["n=5", "n=8", "n=16", "n=32"]:
        c = R[k]["curve"]
        axes[0].plot(NS, [c[str(N)] for N in NS], "-o", ms=3.5, label=k)
    axes[0].set_ylabel("% populations with "
                       "$\\arg\\max c_N = \\arg\\max \\bar{r}$")
    axes[0].legend(fontsize=8, title="responses", title_fontsize=8)
    for k in ["U=2", "U=3", "U=5", "U=8"]:
        c = R[k]["curve"]
        axes[1].plot(NS, [c[str(N)] for N in NS], "-o", ms=3.5, label=k)
    axes[1].legend(fontsize=8, title="user types", title_fontsize=8)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("$N$  (inference-time budget)")
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "h4c_robustness.png"), dpi=150)
    plt.close(fig)

    f = os.path.join(OUT, "summary.json")
    S = json.load(open(f)) if os.path.exists(f) else {}
    S["H4c_robustness"] = R
    json.dump(S, open(f, "w"), indent=2, default=float)
    print("\n  done in %.0fs -> %s" % (time.time() - t0, OUT))


if __name__ == "__main__":
    main()
