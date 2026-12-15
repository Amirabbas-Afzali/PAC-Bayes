"""Decompose certificates into the terms of the code length (6), ln(1/delta) and the empirical risk.

    PYTHONPATH=src python scripts/plots/bound_decomposition.py <model results dir> <out prefix>

Uses the Pinsker (McAllester) form of the Occam bound, which is additive:
    R <= R_hat + sqrt((C + ln(1/delta)) / (2n)),   C = sum_i C_i.
The square-root slack S is split across the nats in proportion, S * C_i / (C + ln 1/delta): this is the
Aumann-Shapley attribution of S (every nat costs the same), so the segments add up to S exactly.
The kl^-1 bound (7), which the certificates actually report, is marked on each bar for comparison.

Writes <out prefix>.json (the numbers) and <out prefix>.png.
"""
import glob
import json
import math
import os
import sys

import numpy as np
from scipy.special import logsumexp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preference.code_length import (PreferenceCode, config_code_nats, default_grid,
                                    elias_delta_bits, scale_code_nats)
from preference.hypothesis import read_certificate, weights
from preference.occam import occam_bound

ROOT, OUT = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "small"  # small: n <= 2,000 + paths; large: n >= 4,000
DELTA = 0.05
LN2 = math.log(2)
LN_DELTA = math.log(1 / DELTA)


def elias_bits(k):  # Lamb's elias_delta_length
    return elias_delta_bits(k)


def gaussian_parts(code, w, c, grid):
    """Split -ln(grid mixture) into: grid choice, weight norm, preference, cell precision."""
    C = np.array([code.code_bound(w, c, e, l) for e, l in grid])
    g = int(C.argmin())
    e, l = grid[g]
    t = code.terms(w, c, e, l)
    total = math.log(len(grid)) - logsumexp(-C)
    return {"grid": total - C[g], "weight_norm": t["weight_norm"], "preference": t["preference"],
            "precision": C[g] - t["weight_norm"] - t["preference"]}, (e, l)


def lamb_parts(details, seed):
    raw, comp = details["raw_stream_bits"], details["compressed_bits"]
    stream = min(raw, comp)
    scale_bits = 16 * details["num_scales"]
    h = stream + 1 + elias_bits(seed)
    total_bits = h + elias_bits(h)
    return {"q_codes": (stream - scale_bits) * LN2, "scale": scale_bits * LN2,
            "seed_flag_len": (total_bits - stream) * LN2}


def overhead_parts(seed, n_scales):
    return {"config_seed": config_code_nats(1, seed), "scale": scale_code_nats(n_scales)}


def entry(label, group, code_name, emp, n, parts, heldout=None):
    C = sum(parts.values())
    A = C + LN_DELTA
    S = math.sqrt(A / (2 * n))
    seg = {k: S * v / A for k, v in parts.items()}
    seg["ln_delta"] = S * LN_DELTA / A
    return {"label": label, "group": group, "code": code_name, "n": n, "emp": emp,
            "heldout": heldout, "code_nats": C, "parts_nats": parts, "segments": seg,
            "pinsker": emp + S, "kl_inv": occam_bound(emp, n, C, DELTA)}


rows = []

# ---------- A: Lamb's LoRA-GT grid, best configuration per n ----------
import csv
summ = list(csv.DictReader(open(f"{ROOT}/preference_summary.csv")))
for n in ((100, 500, 2000, 28984) if MODE == "small" else (4000, 8000, 28984)):
    cand = [r for r in summ if int(r["n"]) == n]
    best = min(cand, key=lambda r: float(r["bound_iso"]))
    run, bits = best["run"], best["bits"]
    u_layer = run.split("tinylora_u")[1].split("_")[0]
    qdir = glob.glob(f"{ROOT}/{run}/quantized_b_{bits}_*")[0]
    fr = json.load(open(f"{qdir}/final_results.json"))
    details, seed = fr["compression_details"], fr["config"]["seed"]
    q, scales = read_certificate(f"{qdir}/quantized_adapter_{bits}bit", details)
    w = weights(q, scales, details["num_units"])
    per_unit = details["total_params"] // details["num_units"]
    c = np.repeat(scales if len(scales) > 1 else np.repeat(scales, details["num_units"]), per_unit)
    F = np.load(f"{ROOT}/fisher/tinylora_u{u_layer}_svdr4_tied_s_1/fisher.npz")["F"]
    code = PreferenceCode(F)
    grid = default_grid(F)
    iso_grid = [g for g in grid if g[1] == 0.0]
    emp = fr["pac_bayes"]["empirical_risk"]
    hf = f"{qdir}/heldout_results.json"
    ho = json.load(open(hf))["zero_one"]["risk"] if os.path.exists(hf) else None
    nn = fr["pac_bayes"]["n"]
    lab = f"n = {n:,}\nu = {u_layer}/layer, {bits}-bit"
    rows.append(entry(lab, "A", "Lamb (Elias/Brotli)", emp, nn, lamb_parts(details, seed), ho))
    for name, G in (("Ours, isotropic", iso_grid), ("Ours, preference", grid)):
        p, at = gaussian_parts(code, w, c, G)
        rows.append(entry(lab, "A", name, emp, nn, {**overhead_parts(seed, len(scales)), **p}, ho))
        # sanity: matches the certificate on file
        pr = json.load(open(f"{qdir}/preference_results.json"))
        key = "gauss_iso" if "iso" in name else "gauss_pref"
        assert sum(rows[-1]["parts_nats"].values()) <= pr["code_nats"][key] + 1e-6, (run, key)  # stored: Lemma 2 only

if MODE == "small":
    # ---------- B: divergence paths (single-scale 4-bit code), from trajectory.json ----------
    TR = f"{ROOT}/trajectory"
    picks = [("tinylora_u4_svdr4_tied_n_500", -1, "π_ref (zero-shot)\nn = 500"),
             ("tinylora_u4_svdr4_tied_n_500", "best", "LoRA-GT u = 4\nn = 500"),
             ("loraxs_r2_n_1000", "best", "LoRA-XS r = 2\nn = 1,000"),
             ("loraxs_r4_n_1000", "best", "LoRA-XS r = 4\nn = 1,000")]
    for key, ep, lab in picks:
        t = json.load(open(glob.glob(f"{TR}/{key}*/trajectory.json")[0]))
        rs = t["rows"]
        if ep == "best":
            r = min([x for x in rs if x["epoch"] >= 1], key=lambda x: x["heldout_risk"])
            lab += f"\nepoch {r['epoch']:.0f} (best held-out)"
        else:
            r = [x for x in rs if x["epoch"] == ep][0]
        seed, n, emp = t["config"]["seed"], r["n"], r["train_risk"]
        ov = overhead_parts(seed, 1)
        u, bits = r["u"], r["bits"]
        rows.append(entry(lab, "B", "Uniform (raw bits)", emp, n,
                          {**ov, "q_codes": u * bits * LN2}, r["heldout_risk"]))
        for name, kk in (("Ours, isotropic", "gauss_k0"), ("Ours, preference κ = 10", "gauss_k10")):
            cd = r["codes"][kk]
            length = cd["code_nats"] - sum(ov.values()) - math.log(49)
            tm = cd["terms"]
            p = {**ov, "grid": math.log(49), "weight_norm": tm["weight_norm"],
                 "preference": tm["preference"],
                 "precision": length - tm["weight_norm"] - tm["preference"]}
            e = entry(lab, "B", name, emp, n, p, r["heldout_risk"])
            assert abs(e["kl_inv"] - cd["bound"]) < 1e-6, (key, kk)
            rows.append(e)

else:
    # ---------- B: LoRA-XS on Lamb's grid (QuIP + GPTQ, one scale per tensor): only Lamb's code applies
    for n in (4000, 8000, 28984):
        for r in (2, 4):
            best = None
            for qdir in sorted(glob.glob(f"{ROOT}/loraxs_r{r}_n_{n}_s_1/quantized_b_*")):
                fr = json.load(open(f"{qdir}/final_results.json"))
                e = entry(f"n = {n:,}", "B", f"r = {r}", fr["pac_bayes"]["empirical_risk"],
                          fr["pac_bayes"]["n"], lamb_parts(fr["compression_details"], fr["config"]["seed"]))
                hf = f"{qdir}/heldout_results.json"
                e["heldout"] = json.load(open(hf))["zero_one"]["risk"] if os.path.exists(hf) else None
                e["bits"] = fr["config"]["current_quant_bits"]
                if best is None or e["kl_inv"] < best["kl_inv"]:
                    best = e
            best["barlabel"] = f"r = {r}\n{best['bits']}-bit"
            rows.append(best)

json.dump(rows, open(OUT + ".json", "w"), indent=1)

# ---------- plot ----------
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f1f1f1"
SEGS = [  # key, label, colour
    ("emp", "Empirical risk R̂", "#9c9c9c"),
    ("precision", "Cell precision:  u ln(1/c) + ½ ln det(2πΩ⁻¹) + c²tr Ω/24  (or Šidák)", "#257de0"),
    ("q_codes", "Lamb / raw: bits of q", "#84b9f3"),
    ("weight_norm", "Weight norm:  ½ ε‖w‖²", "#f47230"),
    ("preference", "Preference:  ½ λ wᵀF̂w", "#6a4ce2"),
    ("grid", "Grid choice of (ε, λ):  ≤ ln |G|", "#00b894"),
    ("scale", "Scale:  −ln π_c(c)", "#f2a600"),
    ("config_seed", "Config + seed:  ln K + Elias(seed)  (Lamb: + flag, Elias(|h|))", "#ee7fac"),
    ("seed_flag_len", "Config + seed:  ln K + Elias(seed)  (Lamb: + flag, Elias(|h|))", "#ee7fac"),
    ("ln_delta", "Confidence:  ln(1/δ)", "#dcdcdc"),
]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(16, 7.6), gridspec_kw={"width_ratios": [1, 1]})
used = set()
TITLES = {"small": ("Lamb's LoRA-GT grid (best configuration per n, Llama Guard 3 1B)",
                    "Divergence paths (4-bit single-scale code; best held-out epoch)"),
          "large": ("Lamb's LoRA-GT grid, n ≥ 4,000 (best configuration per n, Llama Guard 3 1B)",
                    "LoRA-XS on Lamb's grid, Lamb's code only (best bits per n and rank)")}[MODE]
for ax, grp, title in ((axes[0], "A", TITLES[0]), (axes[1], "B", TITLES[1])):
    rs = [r for r in rows if r["group"] == grp]
    labels = list(dict.fromkeys(r["label"] for r in rs))
    codes = list(dict.fromkeys(r["code"] for r in rs))
    width, gap = 0.26, 0.06
    ymax = max(r["pinsker"] for r in rs) * 1.07
    ax.axhspan(0.5, max(ymax, 1.05), color=SHADE, zorder=0)
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    for gi, lab in enumerate(labels):
        for ci, cn in enumerate(codes):
            r = [x for x in rs if x["label"] == lab and x["code"] == cn][0]
            x = gi + (ci - (len(codes) - 1) / 2) * (width + gap / 3)
            bottom = 0.0
            for key, name, col in SEGS:
                h = r["emp"] if key == "emp" else r["segments"].get(key, 0.0)
                if h <= 0:
                    continue
                ax.bar(x, h, width, bottom=bottom, color=col, edgecolor="white", linewidth=1.2,
                       hatch="///" if key == "ln_delta" else None, zorder=3)
                used.add(name)
                bottom += h
            ax.plot([x - width / 2, x + width / 2], [r["kl_inv"]] * 2, color=INK, lw=2.4, zorder=5,
                    )
            used.add("kl")
            if r["heldout"] is not None:
                ax.scatter([x], [r["heldout"]], marker="_", s=260, lw=2.4, color="#ec4647", zorder=6)
                used.add("ho")
            ax.text(x, bottom + 0.012, f"{bottom:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
            ax.text(x, -0.012, r.get("barlabel") or {"Lamb (Elias/Brotli)": "Lamb", "Uniform (raw bits)": "raw",
                               "Ours, isotropic": "iso", "Ours, preference": "pref",
                               "Ours, preference κ = 10": "pref"}[cn],
                    ha="center", va="top", fontsize=8.5, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9, color=INK)
    ax.tick_params(axis="x", length=0, pad=30 if any(x.get("barlabel") for x in rs) else 18)
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Pinsker-form bound  R̂ + √((C + ln 1/δ)/2n)")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
h, seen = [], set()
for key, name, col in SEGS:  # bottom of the stack first
    if name in seen:
        continue
    seen.add(name)
    h.append(Patch(facecolor=col, edgecolor="white", hatch="///" if key == "ln_delta" else None, label=name))
h += [Line2D([], [], color=INK, lw=2.6, label="kl⁻¹ bound (7), as certified"),
      Line2D([], [], color="#ec4647", lw=2.6, label="held-out error (unused pool examples)")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.04, 0.945), ncol=3, frameon=False, fontsize=9,
           labelcolor=INK, columnspacing=2.2)
fig.suptitle("Where the bound comes from: empirical risk + each term of the code length (6) + ln(1/δ)",
             x=0.04, ha="left", fontsize=13.5, color=INK, y=0.99)
NOTE = {"small": "Red tick: held-out error (none at the full pool).\nShaded: ≥ 0.5, no better than guessing; dashed: 1 (trivial). δ = 0.05. Iso/pref = best grid point of our Gaussian cell code with λ = 0 / λ free; raw = u·b bits, as Lamb's uncompressed stream.",
        "large": "Red tick: held-out error (none at the full pool).\nShaded: ≥ 0.5, no better than guessing. δ = 0.05. LoRA-XS: Lamb's stream = Brotli(q codes + 112 bf16 scales, 16 bits each); our Gaussian code does not apply to its rotated GPTQ grid."}[MODE]
fig.text(0.04, 0.005,
         "Each bar is the Pinsker-form bound; its √ slack is split across the nats in proportion (Aumann–Shapley "
         "attribution, every nat costs the same). Black tick: the kl⁻¹ bound (7) we actually certify (tighter). " + NOTE,
         fontsize=8.3, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 0.83))
fig.savefig(OUT + ".png", dpi=160, facecolor="white")
for r in rows:
    p = r["parts_nats"]
    print(f"{r['group']} {r['label'].splitlines()[0]:22s} {r['code']:26s} R̂ {r['emp']:.3f} C {r['code_nats']:8.1f} "
          f"pinsker {r['pinsker']:.3f} kl⁻¹ {r['kl_inv']:.3f} | " + " ".join(f"{k} {v:.1f}" for k, v in p.items()))
