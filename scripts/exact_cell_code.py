"""How loose is Lemma 2 (and the Sidak bound)? Compare with the exact cell mass.

    PYTHONPATH=src python scripts/exact_cell_code.py <model results dir>

lambda = 0: the prior N(0, eps^-1 I) factorises, so for the box cell of w = c q
    pi(q | c) = prod_i [Phi(sqrt(eps)(w_i + c/2)) - Phi(sqrt(eps)(w_i - c/2))]     (exact).
lambda > 0: N(0, Omega^-1) = P0(w) exp(-lam/2 w'Fw) / Z with P0 = N(0, eps^-1 I), Z = det(I + lam F/eps)^-1/2,
so pi = P0(cell) E_{P0|cell}[exp(-lam/2 w'Fw)] / Z and, by Jensen on the tilt only,
    -ln pi <= -ln P0(cell) + lam/2 E_{P0|cell}[w'Fw] + ln Z,
with E[w'Fw] = m'Fm + sum_i F_ii v_i from the truncated-normal means m_i and variances v_i (closed form).
"""
import glob
import json
import math
import sys

import numpy as np
from scipy.special import log_ndtr, logsumexp
from scipy.stats import truncnorm

from preference.code_length import PreferenceCode, default_grid
from preference.hypothesis import read_certificate, weights
from preference.occam import occam_bound

ROOT = sys.argv[1]


def log_interval(a, b):
    """ln(Phi(b) - Phi(a)) for a < b, stable in both tails."""
    flip = a > 0
    a2, b2 = np.where(flip, -b, a), np.where(flip, -a, b)
    lb, la = log_ndtr(b2), log_ndtr(a2)
    return lb + np.log1p(-np.exp(np.minimum(la - lb, -1e-300)))


def exact_iso(w, c, eps):
    s = math.sqrt(eps)
    return float(-log_interval(s * (w - c / 2), s * (w + c / 2)).sum())


def tilted(w, c, eps, lam, F, phi):
    nll0 = exact_iso(w, c, eps)
    if lam == 0:
        return nll0
    sd = 1 / math.sqrt(eps)
    a, b = (w - c / 2) / sd, (w + c / 2) / sd
    m, v = truncnorm.stats(a, b, loc=0, scale=sd, moments="mv")
    m, v = np.asarray(m, float), np.asarray(v, float)
    EwFw = float(m @ F @ m + np.diag(F) @ v)
    lnZ = -0.5 * float(np.log1p(lam * phi / eps).sum())
    return nll0 + 0.5 * lam * EwFw + lnZ


out = []
for fr_path in sorted(glob.glob(f"{ROOT}/tinylora_u*_n_*_s_1/quantized_b_*/final_results.json")):
    qdir = fr_path.rsplit("/", 1)[0]
    fr = json.load(open(fr_path))
    pr = json.load(open(f"{qdir}/preference_results.json"))
    d = fr["compression_details"]
    bits = fr["config"]["current_quant_bits"]
    q, scales = read_certificate(f"{qdir}/quantized_adapter_{bits}bit", d)
    w = weights(q, scales, d["num_units"])
    c = float(scales[0])
    u_layer = qdir.split("tinylora_u")[1].split("_")[0]
    F = np.load(f"{ROOT}/fisher/tinylora_u{u_layer}_svdr4_tied_s_1/fisher.npz")["F"]
    code = PreferenceCode(F)
    phi = np.clip(np.linalg.eigvalsh(F), 0, None)
    grid = default_grid(F)
    iso_grid = [g for g in grid if g[1] == 0.0]
    res = {"run": qdir.split("/")[-2], "bits": bits, "u": len(w), "n": fr["pac_bayes"]["n"],
           "emp": fr["pac_bayes"]["empirical_risk"], "overhead": pr["overhead_nats"]}
    for name, G in (("iso", iso_grid), ("pref", grid)):
        Cb = np.array([code.code_bound(w, c, e, l) for e, l in G])
        Cx = np.array([tilted(w, c, e, l, F, phi) for e, l in G])
        assert (Cx <= Cb + 1e-6).all() or name == "pref", "exact iso must not exceed its upper bound"
        res[name] = {"bound_code": math.log(len(G)) - logsumexp(-Cb) + res["overhead"],
                     "exact_code": math.log(len(G)) - logsumexp(-Cx) + res["overhead"],
                     "best_gap_at_same_point": float((Cb - Cx).max())}
        for k in ("bound_code", "exact_code"):
            res[name][k.replace("code", "risk")] = occam_bound(res["emp"], res["n"], res[name][k], 0.05)
    out.append(res)

json.dump(out, open("reports/exact_cell_code.json", "w"), indent=1)
print(f"{'run':38s} bits   u      n | iso: bound→exact nats  (Δ) | bound→exact cert | pref Δ nats")
for r in out:
    i, p = r["iso"], r["pref"]
    print(f"{r['run']:38s} {r['bits']}  {r['u']:3d} {r['n']:6d} | {i['bound_code']:7.1f}→{i['exact_code']:7.1f} "
          f"({i['bound_code'] - i['exact_code']:5.2f}) | {i['bound_risk']:.4f}→{i['exact_risk']:.4f} | "
          f"{p['bound_code'] - p['exact_code']:5.2f}")
gi = np.array([r["iso"]["bound_code"] - r["iso"]["exact_code"] for r in out])
gp = np.array([r["pref"]["bound_code"] - r["pref"]["exact_code"] for r in out])
gr = np.array([r["iso"]["bound_risk"] - r["iso"]["exact_risk"] for r in out])
print(f"\nnats saved by exact iso: median {np.median(gi):.2f}, max {gi.max():.2f}; pref (tilted): median {np.median(gp):.2f}, "
      f"max {gp.max():.2f}; certificate improvement: median {np.median(gr):.4f}, max {gr.max():.4f}")
