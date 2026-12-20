"""Chain-rule certificate for an adapter (default LoRA r = 1; args: <tag> <name>) (Llama Guard 3 1B, seed 1), one panel per dataset:
certified bound against held-out error. With chain_certify_sweep.json (--eval_frontier) the whole
trade-off curve is drawn and the tau picks are marked on it; otherwise only the tau picks.
Crosses: the behavioural code (tau = 0.05). Dashed: trained LoRA; dotted: pi_ref.

    python scripts/plots/plot_chain_certify.py <experiments dir> <out.png>
"""
import json
import os
import sys

import matplotlib.pyplot as plt

E, OUT = sys.argv[1], sys.argv[2]
TAG, NAME = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("lora_r1", "LoRA r = 1")
SETS = [("BeaverTails", "BeaverTails"), ("Aegis-AI-Content-Safety-Dataset-2.0", "Aegis 2.0")]
NS = [(8000, "n = 8k", "#f2a541", "o"), (24984, "n = 25k", "#5b3ab0", "s")]
INK, INK2, SHADE = "#191919", "#666666", "#ececec"


def load(run):
    for name in ("chain_certify_sweep.json", "chain_certify.json"):
        if os.path.exists(f"{run}/{name}"):
            return json.load(open(f"{run}/{name}"))
    return None


panels = [(ds, lab) for ds, lab in SETS
          if any(load(f"{E}/{ds}/Llama-Guard-3-1B/sweep/{TAG}_n_{n}_e6_s_1") for n, *_ in NS)]
fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + 2.6, 4.3), squeeze=False)
for ax, (ds, dlab) in zip(axes[0], panels):
    base = f"{E}/{ds}/Llama-Guard-3-1B/sweep"
    ref = None
    for n, lab, col, mk in NS:
        run = f"{base}/{TAG}_n_{n}_e6_s_1"
        d = load(run)
        if d is None:
            continue
        fr = sorted([p for p in d["points"] if "heldout_risk" in p], key=lambda p: p["dis_cal"])
        if fr:
            ax.plot([p["heldout_risk"] for p in fr], [p["B"] for p in fr], color=col, lw=1.2, alpha=0.6,
                    marker=mk, ms=3.5, mfc="white", label=f"{NAME}, chain-rule code, {lab}")
        seen = {}
        for r in d["results"]:
            if "B" not in r:
                continue
            key = (round(r["heldout_risk"], 4), round(r["B"], 4))
            seen.setdefault(key, []).append(r["tau"])
        for k, ((h, b), taus) in enumerate(seen.items()):
            ax.scatter(h, b, color=col, marker=mk, s=60, zorder=3,
                       label=None if fr or k else f"{NAME}, chain-rule code, {lab}")
            all_t = sorted(r["tau"] for r in d["results"])
            txt = (f"τ = {taus[0]:g}" if len(taus) == 1 else
                   f"τ ≥ {min(taus):g}" if max(taus) == all_t[-1] else f"τ = {min(taus):g}–{max(taus):g}")
            ax.annotate(txt, (h, b), xytext=(7, -12) if n == 8000 else (7, 5), textcoords="offset points",
                        fontsize=8, color=col)
        ax.axvline(d["trained"]["heldout_risk"], color=col, ls="--", lw=1.3,
                   label=f"Trained {NAME}, held-out error, {lab}")
        p = json.load(open(f"{run}/preserve_damped.json"))
        r = [x for x in p["results"] if x["tau"] == 0.05][0]
        ax.scatter(r["heldout_risk"], min(r["B"], 1.0), marker="x", s=45, color=col, lw=1.4, zorder=3,
                   label=f"{NAME}, behavioural code, {lab}")
        ref = [x for x in json.load(open(f"{run}/trajectory.json"))["rows"] if x["epoch"] == -1][0]["heldout_risk"]
    ax.axhspan(0.5, 1.04, color=SHADE, zorder=0)
    ax.axvline(ref, color=INK, ls=":", lw=1.2, label="π_ref, held-out error")
    ax.set_ylim(0.2, 1.04)
    ax.set_xlabel("Held-out error")
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"Llama Guard 3 1B · {dlab} · {NAME}", loc="left", fontsize=11, color=INK)
axes[0, 0].set_ylabel("Certified bound")
axes[0, -1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
fig.savefig(OUT, dpi=150, bbox_inches="tight")
