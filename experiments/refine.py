"""
(a) Replot the E4 frontier with a plain log KL axis (all KL > 0).
(b) Re-run E2 with more seeds -- it is the figure carrying the central
    theoretical claim, and 6 seeds left it too noisy to read.

Note on the E2 design: graded_instance draws quality, rhat and p_ref from the
same seed stream regardless of m, so instances ARE matched across judge
resolutions. Residual non-monotonicity is structure, not instance mismatch:
the gap needs BOTH within-level selector discrimination (decreasing in m) and
judge discrimination between levels (increasing in m), so it can peak in the
middle. More seeds decide whether that peak is real.
"""

import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_experiments import frontier, matched_kl_delta, OUT
from instances import graded_instance

# ---------------------------------------------------------------- (a) replot
with open(os.path.join(OUT, "summary.json")) as f:
    S = json.load(f)
rows = S["E4"]["rows"]

fig, ax = plt.subplots(figsize=(6.4, 4.4))
for key, lab, st in (("u", "unrestricted (Thm. 1)", "-o"),
                     ("c", "CTRL class $\\Phi\\circ C$ (best $\\Phi$)", "-s"),
                     ("e", "exp-tilt $\\Phi_t=\\mathrm{sign}(t)e^{tu}$", "--^")):
    k = np.array([r["kl_" + key] for r in rows])
    p = np.array([r["pass_" + key] for r in rows])
    o = np.argsort(k)
    ax.plot(k[o], p[o], st, ms=4, label=lab)
ax.axhline(S["E4"]["passN_ref"], color="gray", ls=":", label="reference policy")
ax.set_xscale("log")
ax.set_xlabel("$D_{KL}(\\pi \\Vert \\pi_{ref})$")
ax.set_ylabel("pass@8")
ax.set_title("Best-of-N with a proxy selector\n"
             "(binary judge, n=12, N=8, verifier AUC 0.90)")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "e4_frontier.png"), dpi=150)
plt.close(fig)
print("replotted e4_frontier.png")

# ------------------------------------------------------------- (b) refine E2
BET = np.geomspace(0.006, 1.0, 12)
ms = [2, 3, 4, 6, 8, 10, 12]
Ns = [4, 8]
SEEDS = list(range(20))

print("\n  %3s %3s %10s %9s %7s" % ("N", "m", "d win@KL", "sem", "seeds"))
table = {}
for N in Ns:
    for m in ms:
        dw = []
        for seed in SEEDS:
            inst = graded_instance(n=12, m_levels=m, verifier_noise=0.6,
                                   N=N, seed=seed)
            d, _ = matched_kl_delta(frontier(inst, betas=BET), field="win")
            dw.append(d)
        dw = np.array(dw)
        table[(N, m)] = dict(mean=float(dw.mean()),
                             sem=float(dw.std(ddof=1) / np.sqrt(len(dw))),
                             n=len(dw))
        print("  %3d %3d %10.5f %9.5f %7d" % (N, m, dw.mean(), table[(N, m)]["sem"],
                                              len(dw)))

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for N in Ns:
    y = [table[(N, m)]["mean"] for m in ms]
    e = [table[(N, m)]["sem"] for m in ms]
    ax.errorbar(ms, y, yerr=e, marker="s", capsize=3, label="N = %d" % N)
ax.axhline(0, color="k", lw=.8)
ax.set_xlabel("judge resolution $m$ = # distinct reward values   (n = 12)")
ax.set_ylabel("win-rate gap at matched KL")
ax.set_title("Gap vanishes exactly when the judge becomes injective\n"
             "($m=n$: every reward is $\\sigma(r)$-measurable)")
ax.legend()
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "e2_gap_vs_judge_resolution.png"), dpi=150)
plt.close(fig)

S["E2_refined"] = dict(("%s|%s" % k, v) for k, v in table.items())
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(S, f, indent=2, default=float)
print("\nrefined E2 written")
