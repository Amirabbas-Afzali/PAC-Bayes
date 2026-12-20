"""Chain-rule pilot vs the single-step (pi_ref) picture for one LoRA (Llama Guard 3 1B, BeaverTails,
LoRA r = 1, n = 8k, seed 1): error of the first-order models as a function of the number of
calibration prompts N whose span the adapter is restricted to, on unseen prompts and on the run's
own training prompts, against the trained LoRA's actual errors.

    python scripts/plots/plot_chain_rule.py <run dir> <capture json> <out.png>
"""
import json
import sys

import matplotlib.pyplot as plt

RUN, CAP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
c = json.load(open(f"{RUN}/chain_rule_pilot.json"))
s = json.load(open(CAP))
srun = [k for k in s["results"] if "_n_8000_" in k][0]
INK, GREY, PURPLE, YELLOW = "#333333", "#9a9a9a", "#5b3ab0", "#f2a541"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, part, title, actual in (
        (axes[0], "unseen", "Unseen prompts", c["trained"]["heldout_risk"]),
        (axes[1], "train", "Its own training prompts", c["trained"]["train_risk"])):
    Ns = c["Ns"]
    ax.plot(Ns, [c["results"][part][str(N)]["err_proj"] for N in Ns], "-o", color=PURPLE, lw=2, ms=5,
            label="Chain rule: B, then A at (A0, B)")
    sN = [N for N in s["Ns"] if N <= max(Ns)]
    ax.plot(sN, [s["results"][srun][part][str(N)]["err_proj"] for N in sN], "--s", color=YELLOW, lw=2,
            ms=5, label="Single step at π_ref (current code)")
    ax.axhline(c["results"][part][str(Ns[0])]["err_ref"], color=GREY, ls=":", lw=1.5,
               label="(A0, B): trained B, A reset")
    ax.axhline(actual, color=INK, lw=1.5, label="Trained LoRA (actual)")
    ax.set_xscale("log")
    ax.set_xticks(Ns, [f"{N // 1000}k" if N >= 1000 else str(N) for N in Ns])
    ax.minorticks_off()
    ax.set_title(f"Llama Guard 3 1B · BeaverTails · LoRA r = 1 · {title}", loc="left", fontsize=10.5,
                 color=INK)
    ax.set_xlabel("Calibration prompts N")
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Error (first-order model)")
axes[0].set_ylim(0, 0.3)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT, dpi=160)
