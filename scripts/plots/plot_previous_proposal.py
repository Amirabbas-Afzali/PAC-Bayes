"""Why the previous proposal (Gaussian cell-mass code with a Fisher preference) did not work.
Llama Guard 3 1B on Aegis 2.0, data from reports/bound_decomposition*.json.

(a) Bound minus Lamb et al.'s bound for the same certified LoRA-GT adapters: the preference code
    (best (eps, eta) on the grid) against the same code with eta = 0 (isotropic).
(b) Where the code length goes, for the certified adapters of growing size u.
(c) Code length against u, with the code length at which the bound turns vacuous (bound = 0.5 at
    training error 0.2, delta = 0.05) for three training-set sizes.

    python scripts/plots/plot_previous_proposal.py <reports dir> <out.png>
"""
import json
import math
import sys

import matplotlib.pyplot as plt
import numpy as np

R, OUT = sys.argv[1], sys.argv[2]
small = json.load(open(f"{R}/bound_decomposition.json"))
large = json.load(open(f"{R}/bound_decomposition_large.json"))
INK, INK2 = "#191919", "#666666"
PREF, ISO, LAMB = "#5b3ab0", "#f2a541", "#9a9a9a"

fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), gridspec_kw={"width_ratios": [1, 1.25, 1.1]})

# (a) difference from Lamb, preference vs eta = 0
ax = axes[0]
A = {}
for e in small + large:
    if e["group"] == "A":
        A.setdefault(e["n"], {})[e["code"]] = e["kl_inv"]
ns = sorted(A)
for code, col, mk, lab in (("Ours, preference", PREF, "o", "Gaussian code with Fisher preference"),
                           ("Ours, isotropic", ISO, "s", "Same code, η = 0 (no preference)")):
    d = [A[n][code] - A[n]["Lamb (Elias/Brotli)"] for n in ns]
    ax.plot(ns, d, color=col, marker=mk, ms=6, lw=1.8, label=lab, alpha=0.9)
ax.axhline(0, color=LAMB, lw=1.5, label="Lamb et al.")
ax.set_xscale("log")
ax.set_xticks(ns, ["100", "500", "2k", "4k", "8k", "29k"])
ax.minorticks_off()
ax.set_ylim(-0.03, 0.01)
ax.set_xlabel("Training examples n")
ax.set_ylabel("Bound − Lamb et al.'s bound")
ax.set_title("(a) Gain over Lamb et al.", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")

# (b) code-length decomposition (eta = 0 code), certified adapters of growing u
ax = axes[1]
rows = [("LoRA-GT, u = 64", next(e for e in small if e["code"] == "Ours, isotropic" and e["n"] == 28984)),
        ("LoRA-XS r = 2, u = 448", next(e for e in small if e["code"] == "Ours, isotropic"
                                        and e["label"].startswith("LoRA-XS r = 2"))),
        ("LoRA-XS r = 4, u = 1,792", next(e for e in small if e["code"] == "Ours, isotropic"
                                          and e["label"].startswith("LoRA-XS r = 4")))]
parts = [("Fixed overhead (scale, grid, seed)", lambda p: p["config_seed"] + p["scale"] + p["grid"], "#cfcfcf"),
         ("Weight norm", lambda p: p["weight_norm"], ISO),
         ("Cell precision  u ln(1/c)", lambda p: p["precision"], "#2d1b69")]
y = np.arange(len(rows))[::-1]
left = np.zeros(len(rows))
for name, f, col in parts:
    v = np.array([f(e["parts_nats"]) for _, e in rows])
    ax.barh(y, v, left=left, color=col, height=0.55, label=name, edgecolor="white", lw=1)
    left += v
for yi, (_, e) in zip(y, rows):
    share = e["parts_nats"]["precision"] / e["code_nats"]
    ax.text(left[list(y).index(yi)] * 1.0 + 40, yi, f"{e['code_nats']:,.0f} nats ({share:.0%} precision)",
            va="center", fontsize=8.5, color=INK2)
ax.set_yticks(y, [r for r, _ in rows])
ax.set_xlim(0, 6400)
ax.set_xlabel("Code length (nats)")
ax.set_title("(b) Where the code length goes (η = 0)", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")

# (c) code length vs u, against the vacuity threshold
ax = axes[2]
def u_of(label):
    if label.startswith("LoRA-XS r = 2"):
        return 448
    if label.startswith("LoRA-XS r = 4"):
        return 1792
    if label.startswith("LoRA-GT u = 4"):
        return 64
    return {"1/layer": 16, "2/layer": 32, "4/layer": 64}[label.split("u = ")[1].split(",")[0]]
pts_iso, pts_pref = [], []
for e in small + large:
    if "u = " not in e["label"] and not e["label"].startswith("LoRA"):
        continue
    if e["code"] == "Ours, isotropic":
        pts_iso.append((u_of(e["label"]), e["code_nats"]))
    elif e["code"].startswith("Ours, preference κ"):
        pts_pref.append((u_of(e["label"]), e["code_nats"]))
ax.scatter(*zip(*pts_iso), color=ISO, marker="s", s=40, zorder=3, label="η = 0 code (certified adapters)")
ax.scatter(*zip(*pts_pref), facecolor="none", edgecolor=PREF, marker="o", s=50, lw=1.6, zorder=3,
           label="Preference forced on (κ = 10)")
kl = 0.2 * math.log(0.2 / 0.5) + 0.8 * math.log(0.8 / 0.5)  # kl(0.2 || 0.5)
for n, ls in ((1000, ":"), (8000, "--"), (29000, "-")):
    cmax = kl * n - math.log(1 / 0.05)
    ax.axhline(cmax, color=INK2, ls=ls, lw=1.1)
    right = n == 1000  # keep clear of the u = 64 points
    ax.text(2900 if right else 11, cmax * 0.9, f"vacuous above this, n = {n // 1000}k", fontsize=8,
            color=INK2, va="top", ha="right" if right else "left")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(10, 3000)
ax.set_ylim(20, 2e4)
ax.set_xlabel("Adapter size u (parameters)")
ax.set_ylabel("Code length (nats)")
ax.set_title("(c) Code length grows with u", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")

for ax in axes:
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.suptitle("Previous proposal · Llama Guard 3 1B · Aegis 2.0", x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT, dpi=160)
