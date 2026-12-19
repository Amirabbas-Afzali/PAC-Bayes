"""Calibration-prompt pilot: captured share of the trained adapter's first-order effect vs N, on
unseen prompts (solid) and on its own training prompts (dashed); n = 8k and 25k (seed 1).

    python scripts/plots/plot_capture.py <capture dir> <out.png>
"""
import json
import sys

import matplotlib.pyplot as plt

D, OUT = sys.argv[1], sys.argv[2]
SPECS = [("loraxs_r4", "LoRA-XS r = 4", "#9a9a9a"), ("loraxs_r8", "LoRA-XS r = 8", "#5b3ab0"),
         ("vera_r256", "VeRA r = 256", "#f2a541"), ("lora_r1", "LoRA r = 1", "#2a9d8f")]
INK = "#333333"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, n in zip(axes, ("8000", "24984")):
    for tag, label, col in SPECS:
        d = json.load(open(f"{D}/{tag}_s_1.json"))
        run = [k for k in d["results"] if f"_n_{n}_" in k][0]
        r = d["results"][run]
        Ns = d["Ns"]
        ax.plot(Ns, [r["unseen"][str(N)]["capture"] for N in Ns], "-o", color=col, ms=4, lw=2,
                label=f"{label}, unseen prompts")
        ax.plot(Ns, [r["train"][str(N)]["capture"] for N in Ns], "--", color=col, lw=1.6,
                label=f"{label}, own training prompts")
    ax.set_xscale("log")
    ticks = [250, 500, 1000, 2000, 4000, 8000, 16000]
    ax.set_xticks(ticks, ["250", "500", "1k", "2k", "4k", "8k", "16k"])
    ax.minorticks_off()
    ax.axvline(2000, color="#999999", lw=1, ls=":", zorder=0)
    ax.set_title(f"Llama Guard 3 1B · BeaverTails · n = {int(n):,}", loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Calibration prompts N")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Captured share of first-order effect")
axes[0].set_ylim(0.78, 1.005)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.savefig(OUT, dpi=160)
