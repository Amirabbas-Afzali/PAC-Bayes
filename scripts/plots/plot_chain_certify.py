"""Chain-rule certificate for LoRA r = 1 (Llama Guard 3 1B, BeaverTails, seed 1).
Left: frontier of code length against disagreement with the trained adapter on calibration prompts.
Right: certified bound against held-out error, with the earlier certificates for comparison.

    python scripts/plots/plot_chain_certify.py <experiments dir> <out.png>
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

E, OUT = sys.argv[1], sys.argv[2]
BASE = f"{E}/BeaverTails/Llama-Guard-3-1B/sweep"
NS = [(8000, "n = 8k", "#f2a541", "o"), (24984, "n = 25k", "#5b3ab0", "s")]
INK, INK2, SHADE = "#191919", "#666666", "#ececec"

fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3))
for n, lab, col, mk in NS:
    d = json.load(open(f"{BASE}/lora_r1_n_{n}_e6_s_1/chain_certify.json"))
    pts = sorted(d["points"], key=lambda p: p["code"])
    front, best = [], 1.0
    for p in pts:
        if p["dis_cal"] < best:
            best = p["dis_cal"]
            front.append(p)
    a.scatter([p["code"] for p in pts], [p["dis_cal"] for p in pts], s=10, color=col, alpha=0.2, lw=0)
    a.plot([p["code"] for p in front], [p["dis_cal"] for p in front], color=col, marker=mk, ms=5, lw=2,
           label=lab)
    for r in d["results"]:
        if "B" not in r:
            continue
        b.scatter(r["heldout_risk"], r["B"], color=col, marker=mk, s=60, zorder=3,
                  label=f"LoRA r = 1, chain-rule code, {lab}" if r["tau"] == 0.15 else None)
        b.annotate(f"τ = {r['tau']:g}", (r["heldout_risk"], r["B"]), xytext=(6, 4),
                   textcoords="offset points", fontsize=8.5, color=INK2)
    ref = [x for x in json.load(open(f"{BASE}/lora_r1_n_{n}_e6_s_1/trajectory.json"))["rows"]
           if x["epoch"] == -1][0]["heldout_risk"]
    for tag, name, m2 in (("loraxs_r2", "LoRA-XS r = 2", "^"), ("loraxs_r8", "LoRA-XS r = 8", "v"),
                          ("lora_r1", "LoRA r = 1, behavioural code", "x")):
        p = json.load(open(f"{BASE}/{tag}_n_{n}_e6_s_1/preserve_damped.json"))
        r = [x for x in p["results"] if x["tau"] == 0.05][0]
        b.scatter(r["heldout_risk"], min(r["B"], 1.0), marker=m2, s=45, facecolor="none" if m2 != "x" else col,
                  edgecolor=col, color=col, lw=1.4, zorder=3, label=f"{name}, {lab}")
a.axhline(0.0, color="none")
a.set_xscale("log")
a.set_xlabel("Code length (nats)")
a.set_ylabel("Disagreement with trained adapter\n(calibration prompts)")
a.legend(frameon=False, fontsize=9)
b.axhspan(0.5, 1.04, color=SHADE, zorder=0)
b.axvline(ref, color=INK, ls=":", lw=1.2, label="π_ref, held-out error")
b.set_ylim(0.2, 1.04)
b.set_xlim(0.15, 0.31)
b.set_xlabel("Held-out error")
b.set_ylabel("Certified bound")
b.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
for ax in (a, b):
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
a.set_title("Llama Guard 3 1B · BeaverTails · LoRA r = 1", loc="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(OUT, dpi=150, bbox_inches="tight")
