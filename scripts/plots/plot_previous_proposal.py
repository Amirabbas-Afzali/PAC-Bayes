"""Why the previous proposal (Gaussian cell-mass code with a Fisher preference) did not work.
Llama Guard 3 1B on Aegis 2.0, data from reports/bound_decomposition*.json.

(a) Bound minus Lamb et al.'s bound for the same certified LoRA-GT adapters: the preference code
    (best (eps, eta) on the grid) against the same code with eta = 0 (isotropic).
(b) Where the code length goes, for the certified adapters of growing size u.
(c) At a fixed n = 1,000: the bound (eta = 0 code) and training error of the certified adapter of
    each size u (LoRA-GT u = 1/2/4 per layer, best bit-width; LoRA-XS r = 2/4 trained path adapters).

    python scripts/plots/plot_previous_proposal.py <reports dir> <out.png> [experiments dir]
"""
import json
import math
import sys

import matplotlib.pyplot as plt
import numpy as np

R, OUT = sys.argv[1], sys.argv[2]
E = sys.argv[3] if len(sys.argv) > 3 else "results/isambard/experiments"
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
    ax.text(left[list(y).index(yi)] * 1.0 + 40, yi, f"{e['code_nats']:,.0f} nats",
            va="center", fontsize=8.5, color=INK2)
ax.set_yticks(y, [r for r, _ in rows])
ax.set_xlim(0, 6400)
ax.set_xlabel("Code length (nats)")
ax.set_title("(b) Where the code length goes (η = 0)", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")

# (c) vacuity as u grows, at a fixed n = 1,000: the eta = 0 code's bound for the certified adapter
# of each size (LoRA-GT u = 1/2/4 per layer: best bit-width; LoRA-XS r = 2/4: trained path adapters)
ax = axes[2]
import glob
pts = []
for k, u in ((1, 16), (2, 32), (4, 64)):
    fs = glob.glob(f"{E}/Aegis-AI-Content-Safety-Dataset-2.0/Llama-Guard-3-1B/"
                   f"tinylora_u{k}_svdr4_tied_n_1000_s_1/quantized_b_*/preference_results.json")
    best = min((json.load(open(f)) for f in fs), key=lambda d: d["bounds"]["zero_one"]["gauss_iso"])
    pts.append((u, best["bounds"]["zero_one"]["gauss_iso"], best["empirical_risk"]["zero_one"], "LoRA-GT"))
for r, u in ((2, 448), (4, 1792)):
    e = next(e for e in small if e["code"] == "Ours, isotropic" and e["label"].startswith(f"LoRA-XS r = {r}"))
    pts.append((u, e["kl_inv"], e["emp"], "LoRA-XS"))
us, bs, es, fam = zip(*pts)
ax.axhspan(0.5, 1.03, color="#ececec", zorder=0)
ax.plot(us, bs, color=ISO, marker="s", ms=7, lw=2, label="Certified bound (η = 0 code)", zorder=3)
ax.plot(us, es, color=INK2, marker="o", ms=5, lw=1.4, ls="--", label="Training error", zorder=3)
ax.text(32, 0.66, "LoRA-GT", fontsize=8.5, color=INK2, ha="center")
ax.text(560, 0.84, "LoRA-XS", fontsize=8.5, color=INK2, ha="left")
ax.text(12.5, 1.0, "vacuous", fontsize=9, color=INK2, va="top")
ax.set_xscale("log")
ax.set_xticks(us, [f"{u:,}" for u in us])
ax.minorticks_off()
ax.set_xlim(11, 3000)
ax.set_ylim(0, 1.03)
ax.set_xlabel("Adapter size u (parameters)")
ax.set_ylabel("Error / certified bound")
ax.set_title("(c) Vacuity as u grows (n = 1,000)", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5, loc="lower left")

for ax in axes:
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.suptitle("Previous proposal · Llama Guard 3 1B · Aegis 2.0", x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT, dpi=160)
