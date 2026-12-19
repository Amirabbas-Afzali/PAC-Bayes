"""Cross-dataset calibration prompts: each run's bound with its own dataset's Fisher (x) against the
bound with the other dataset's Fisher (y); 4 settings x 4 adapters x n in {1k, 4k, 25k} x 3 seeds.
Hollow markers: either pick kept at most one non-zero coordinate (it is essentially pi_ref).

    python scripts/plots/plot_xfisher.py <experiments dir> <out.png>
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

E, OUT = sys.argv[1], sys.argv[2]
SETTINGS = [("Aegis-AI-Content-Safety-Dataset-2.0/Llama-Guard-3-1B", "Llama Guard 3 1B · Aegis 2.0", "#5b3ab0"),
            ("Aegis-AI-Content-Safety-Dataset-2.0/Qwen3Guard-Gen-0.6B", "Qwen3Guard 0.6B · Aegis 2.0", "#f2a541"),
            ("BeaverTails/Llama-Guard-3-1B", "Llama Guard 3 1B · BeaverTails", "#2a9d8f"),
            ("BeaverTails/Qwen3Guard-Gen-0.6B", "Qwen3Guard 0.6B · BeaverTails", "#c8553d")]
ADAPTERS = [("loraxs_r2", "LoRA-XS r = 2", "o"), ("loraxs_r4", "LoRA-XS r = 4", "s"),
            ("loraxs_r8", "LoRA-XS r = 8", "^"), ("tinylora_u4_svdr4_tied", "TinyLoRA u = 4", "D")]
INK = "#333333"
# left out of the figure: (setting root, adapter tag)
SKIP = {("Aegis-AI-Content-Safety-Dataset-2.0/Qwen3Guard-Gen-0.6B", "loraxs_r8")}


def pick(path):
    r = [x for x in json.load(open(path))["results"] if x["tau"] == 0.05]
    return (r[0]["B"], r[0]["nonzero"]) if r else (np.nan, 0)


fig, ax = plt.subplots(figsize=(6.6, 6.2))
for root, sname, col in SETTINGS:
    for tag, _, mk in ADAPTERS:
        if (root, tag) in SKIP:
            continue
        for n in (1000, 4000, 24984):
            for s in (1, 2, 3):
                d = f"{E}/{root}/sweep/{tag}_n_{n}_e6_s_{s}"
                (bo, no), (bx, nx) = pick(f"{d}/preserve_damped.json"), pick(f"{d}/preserve_xfisher.json")
                ref = min(no, nx) <= 1
                ax.scatter(bo, bx, marker=mk, s=34, linewidths=1.3, alpha=0.85, zorder=3 if ref else 2,
                           facecolors="none" if ref else col, edgecolors=col)
lim = (0.15, 1.0)
ax.plot(lim, lim, color="#999999", lw=1, zorder=0)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Bound, calibration prompts from the same dataset")
ax.set_ylabel("Bound, calibration prompts from the other dataset")
ax.grid(alpha=0.25)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
h = [plt.Line2D([], [], ls="", marker="o", color=c, label=nm) for _, nm, c in SETTINGS]
h += [plt.Line2D([], [], ls="", marker=mk, color="#777777", label=nm) for _, nm, mk in ADAPTERS]
h += [plt.Line2D([], [], ls="", marker="o", color=INK, mfc="none", label="pick ≈ π_ref (≤ 1 non-zero)")]
ax.legend(handles=h, loc="upper left", frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT, dpi=160)
