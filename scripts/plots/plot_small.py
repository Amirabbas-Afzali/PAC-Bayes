"""Lamb's small datasets (Egida, OpenAI Moderation) trained on the whole pool, with calibration
prompts borrowed from Aegis or BeaverTails. Top: certified bound (ours tau = 0.05 with each borrowed
Fisher, Lamb et al.); bottom: held-out (test split) error of the trained and the rounded adapter,
and the test-error upper bound (trained held-out + D). Mean and range over 3 seeds.

    python scripts/plots/plot_small.py <experiments dir> <out.png>
"""
import glob
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

E, OUT = sys.argv[1], sys.argv[2]
PANELS = [("Egida", "Llama-Guard-3-1B", "Llama Guard 3 1B · Egida"),
          ("Egida", "Qwen3Guard-Gen-0.6B", "Qwen3Guard 0.6B · Egida"),
          ("openai-moderation-api-evaluation", "Llama-Guard-3-1B", "Llama Guard 3 1B · OpenAI Moderation"),
          ("openai-moderation-api-evaluation", "Qwen3Guard-Gen-0.6B", "Qwen3Guard 0.6B · OpenAI Moderation")]
ADAPTERS = [("loraxs_r2", "LoRA-XS\nr = 2"), ("loraxs_r4", "LoRA-XS\nr = 4"),
            ("loraxs_r8", "LoRA-XS\nr = 8"), ("tinylora_u4_svdr4_tied", "TinyLoRA\nu = 4")]
GREY, PURPLE, YELLOW, LIGHT, INK, DARK = "#9a9a9a", "#5b3ab0", "#f2a541", "#f9d8a6", "#333333", "#555555"
SHADE = "#ececec"


def collect(ds, model, tag):
    out = {k: [] for k in ("lamb", "aegis", "bt", "held_r", "held_w", "upper", "ref")}
    for s in (1, 2, 3):
        d = glob.glob(f"{E}/{ds}/{model}/small/{tag}_n_*_e6_s_{s}")
        if not d:
            continue
        d = d[0]
        for name, key in (("aegis", "aegis"), ("beavertails", "bt")):
            p = json.load(open(f"{d}/preserve_cal_{name}.json"))
            r = [x for x in p["results"] if x["tau"] == 0.05]
            if not r:
                continue
            out[key].append(r[0]["B"])
            if name == "aegis":
                out["held_r"].append(r[0]["heldout_risk"])
                out["held_w"].append(p["deployed"]["heldout_risk"])
                out["upper"].append(p["deployed"]["heldout_risk"] + r[0]["D"][str(p["m"])]["D"])
        out["ref"].append([x for x in json.load(open(f"{d}/trajectory.json"))["rows"]
                           if x["epoch"] == -1][0]["heldout_risk"])
        fs = glob.glob(f"{E}/{ds}/{model}/{tag}_n_*_s_{s}/quantized_b_*/final_results.json")
        if fs:
            out["lamb"].append(min(json.load(open(f))["pac_bayes"]["bounds"]["Catoni"] for f in fs))
    return out


def bars(ax, x, vals, width, color, label, **kw):
    m = np.array([np.mean(v) if v else np.nan for v in vals])
    lo = m - np.array([np.min(v) if v else np.nan for v in vals])
    hi = np.array([np.max(v) if v else np.nan for v in vals]) - m
    ax.bar(x, m, width, color=color, label=label, yerr=[lo, hi], capsize=2.5,
           error_kw={"elinewidth": 1, "ecolor": INK}, **kw)


fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), sharey="row")
x = np.arange(len(ADAPTERS))
for j, (ds, model, title) in enumerate(PANELS):
    data = [collect(ds, model, t) for t, _ in ADAPTERS]
    ax = axes[0, j]
    ax.axhspan(0.5, 1.05, color=SHADE, zorder=0, label="Vacuous (≥ 0.5)")
    w = 0.26
    bars(ax, x - w, [d["lamb"] for d in data], w, GREY, "Lamb et al.")
    bars(ax, x, [d["aegis"] for d in data], w, YELLOW, "Behavioural code (τ = 0.05), calibration prompts from Aegis")
    bars(ax, x + w, [d["bt"] for d in data], w, LIGHT,
         "Behavioural code (τ = 0.05), calibration prompts from BeaverTails", hatch="///", edgecolor=YELLOW)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylim(0, 1.05)
    ax = axes[1, j]
    bars(ax, x - w, [d["held_w"] for d in data], w, DARK, "Trained adapter, held-out error")
    bars(ax, x, [d["held_r"] for d in data], w, YELLOW, "Behavioural code (τ = 0.05), held-out error", alpha=0.9)
    bars(ax, x + w, [d["upper"] for d in data], w, PURPLE, "Behavioural code (τ = 0.05), test-error upper bound", alpha=0.9)
    ref = np.mean([np.mean(d["ref"]) for d in data])
    ax.axhline(ref, color=INK, ls=":", lw=1.3, label="π_ref, held-out error")
    ax.set_ylim(0, 0.5)
    for a in axes[:, j]:
        a.set_xticks(x, [l for _, l in ADAPTERS], fontsize=9)
        a.grid(axis="y", alpha=0.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
axes[0, 0].set_ylabel("Certified bound")
axes[1, 0].set_ylabel("Held-out error / upper bound")
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=4.5)
h0, l0 = axes[0, 0].get_legend_handles_labels()
h1, l1 = axes[1, 0].get_legend_handles_labels()
fig.legend(h0, l0, loc="upper center", ncol=4, frameon=False, fontsize=9.5)
top = axes[1, 0].get_position().y1
fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.5, top + 0.005), ncol=4, frameon=False,
           fontsize=9.5)
fig.savefig(OUT, dpi=150)
