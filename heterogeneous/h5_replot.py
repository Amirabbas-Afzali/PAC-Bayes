"""
Final H5 figure, built from summary.json.

Left  : TV shift induced by the inference budget N, against the TV that
        actually flips NBC rankings (ours, and the paper's Pew figure).
Right : flip rate vs TV for the three TV-MATCHED arms from h5b_control.py.
        This replaces the earlier random-Dirichlet comparison, whose control
        arm had n=44 above TV 0.5 -- the region where BoN actually operates --
        and which consequently read "no difference" in error.
"""

import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
S = json.load(open(os.path.join(OUT, "summary.json")))

q1 = S["H5"]["q1"]
NS = sorted(int(k) for k in q1)
tvs = [max(0.0, q1[str(N)]["tv_med"]) for N in NS]
flip = [100 * q1[str(N)]["flip"] for N in NS]
med_flip_tv = S["H5"]["min_tv_median"]

fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

ax = axes[0]
ax.plot(NS, tvs, "-o", color="#E45756", label="TV induced by $N$")
ax.axhline(med_flip_tv, color="k", ls="--", lw=1.1,
           label="median TV that flips the winner (%.2f)" % med_flip_tv)
ax.axhline(0.23, color="gray", ls=":", lw=1.1,
           label="Shirali et al., 19 Pew surveys (0.23)")
ax.axvline(2, color="#E45756", lw=.8, alpha=.5)
ax.annotate("$N{=}2$ already exceeds\nthe flip threshold",
            xy=(2, 0.24), xytext=(4.2, 0.10), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=.9, color="#333"))
ax.set_xscale("log", base=2)
ax.set_xlabel("$N$   (inference-time budget)")
ax.set_ylabel("TV$(\\pi_{ref}^{BoN(N)},\\ \\pi_{ref})$")
ax.legend(fontsize=7, loc="lower right")
ax.grid(alpha=.3)

ax = axes[1]
arms = (("bon", "BoN on $\\bar r$ (real selector)", "-o", "#4C78A8"),
        ("permuted", "permuted selector (TV-matched)", "-s", "#F58518"),
        ("antibon", "anti-BoN, $-\\bar r$ (TV-matched)", "-^", "#72B7B2"))
lo_keys = sorted(S["H5b"], key=float)
for key, lab, st, col in arms:
    xs, ys, es = [], [], []
    for k in lo_keys:
        cell = S["H5b"][k].get(key)
        if not cell:
            continue
        xs.append(float(k) + 0.06)
        ys.append(100 * cell["flip"])
        es.append(100 * cell["se"])
    ax.errorbar(xs, ys, yerr=es, fmt=st, color=col, capsize=3, ms=5, label=lab)
ax.set_xlabel("TV distance from $\\pi_{ref}$")
ax.set_ylabel("% of populations whose NBC winner changed")
ax.legend(fontsize=7.5, loc="upper left")
ax.grid(alpha=.3)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "h5_tv_shift.png"), dpi=150)
plt.close(fig)
print("replotted -> h5_tv_shift.png")
