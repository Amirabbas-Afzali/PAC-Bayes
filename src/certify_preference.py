"""Certify a finished run_pipeline.py run with preference-shaped codes, next to Lamb et al.'s code.

    uv run python src/certify_preference.py --run_dir experiments/<dataset>/<model>/<run> \\
        --fisher_dir experiments/<dataset>/<model>/fisher/<adapter tag>_s_<seed>

For every quantised adapter (c, q) of the run, all with the same kl Occam bound (7) and delta:
    lamb          Lamb et al.'s code: (|h| + Elias(|h|)) ln 2, |h| from Brotli or raw bits
    gauss_iso     the Gaussian cell code with no preference: lam = 0, a grid over eps
    gauss_pref    the preference code: the full (eps, lam) grid, lam = 0 included
plus, for interpretation only (not certificates): the continuous optima over (eps, lam), the
Lemma 3 decomposition at the best grid point and Proposition 1's criterion rho(w*) < tr(F)/u.
The Gaussian codes also pay for the configuration (n_configs choices and the Elias-coded seed)
and for each bfloat16 scale. No forward pass: only the run's results, certificate files and F.

Writes preference_results.json next to each final_results.json and prints a table.
"""

import argparse
import glob
import json
import os

import numpy as np

from bounds import kl_upper_bound
from preference.code_length import (
    PreferenceCode,
    config_code_nats,
    default_grid,
    scale_code_nats,
)
from preference.hypothesis import read_certificate, weights
from preference.occam import occam_bound

FRAME_KEYS = ["base_model", "adapter_type", "rank", "svd_rank", "weight_tying", "seed"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--fisher_dir", required=True)
    p.add_argument("--delta", type=float, default=0.05, help="Failure probability (Lamb's beta).")
    p.add_argument("--n_configs", type=int, default=1,
                   help="Size of the configuration set fixed in advance (u, bits, ...); "
                        "Lamb et al.'s |h| charges only the seed, so 1 matches it.")
    return p.parse_args()


def load_fisher(fisher_dir):
    with open(os.path.join(fisher_dir, "fisher_meta.json")) as f:
        meta = json.load(f)
    return np.load(os.path.join(fisher_dir, "fisher.npz"))["F"], meta


def widths(scales, details) -> np.ndarray:
    per_unit = details["total_params"] // details["num_units"]
    s = scales if len(scales) > 1 else np.repeat(scales, details["num_units"])
    return np.repeat(s, per_unit)


def certify_one(results, cert_dir, code: PreferenceCode, grid, args, brier=None) -> dict:
    cfg, details, pb = results["config"], results["compression_details"], results["pac_bayes"]
    q, scales = read_certificate(cert_dir, details)
    w = weights(q, scales, details["num_units"])
    c = widths(scales, details)
    if len(w) != code.u:
        raise ValueError(f"adapter has {len(w)} coordinates, the Fisher {code.u}")

    overhead = config_code_nats(args.n_configs, cfg["seed"]) + scale_code_nats(len(scales))
    iso_grid = [g for g in grid if g[1] == 0.0]
    iso_q, iso_at = code.grid_code_bound(w, c, iso_grid)
    pref_q, pref_at = code.grid_code_bound(w, c, grid)
    codes = {
        "lamb": kl_upper_bound(pb["hypothesis_bits"]),
        "gauss_iso": overhead + iso_q,
        "gauss_pref": overhead + pref_q,
    }
    losses = {"zero_one": (pb["empirical_risk"], pb["n"])}
    if brier is not None:
        losses["brier"] = (brier["pac_bayes"]["empirical_risk"], brier["pac_bayes"]["n"])
    bounds = {loss: {name: occam_bound(r, n, nats, args.delta) for name, nats in codes.items()}
              for loss, (r, n) in losses.items()}

    eps_iso, cont_iso = code.best_isotropic(w, c)
    eps_c, lam_c, cont_pref = code.best_continuous(w, c)
    rho = code.rho(w) if np.any(w) else float("nan")
    return {
        "bits": cfg["current_quant_bits"], "u": code.u, "n": pb["n"],
        "num_scales": len(scales), "q_nonzero": int(np.count_nonzero(q)),
        "norm_w": float(np.linalg.norm(w)), "max_abs_q": int(np.abs(q).max()),
        "code_nats": codes, "overhead_nats": overhead, "grid_size": len(grid),
        "best_grid_point": {"iso": iso_at, "pref": pref_at},
        "bounds": bounds,
        "empirical_risk": {k: v[0] for k, v in losses.items()},
        "test_risk": results.get("test_risk"),
        "lamb_catoni": pb["bounds"]["Catoni"],
        "interpretation": {
            "continuous_iso": {"eps": eps_iso, "q_code_nats": cont_iso},
            "continuous_pref": {"eps": eps_c, "lam": lam_c, "q_code_nats": cont_pref},
            "preference_gain_nats": cont_iso - cont_pref,
            "lemma3_terms_at_best_grid_point": code.terms(w, c, *pref_at),
            "rho": rho, "mean_eig": code.trF / code.u,
            "prop1_preference_helps": bool(rho < code.trF / code.u),
            "half_wFw": 0.5 * code.quad_F(w),
        },
    }


def main():
    args = parse_args()
    F, meta = load_fisher(args.fisher_dir)
    code = PreferenceCode(F)
    grid = default_grid(F)
    paths = sorted(glob.glob(os.path.join(args.run_dir, "quantized_b_*", "final_results.json")))
    if not paths:
        raise SystemExit(f"No quantized_b_*/final_results.json under {args.run_dir}")

    rows = []
    for path in paths:
        with open(path) as f:
            results = json.load(f)
        cfg = results["config"]
        mismatch = {k: (cfg[k], meta["config"][k]) for k in FRAME_KEYS if cfg[k] != meta["config"][k]}
        if mismatch:
            raise SystemExit(f"{path}: Fisher computed in another frame: {mismatch}")
        if cfg["dataset_name"] != meta["config"]["dataset_name"]:
            print(f"[warn] Fisher from {meta['config']['dataset_name']}, run on {cfg['dataset_name']}")
        qdir = os.path.dirname(path)
        brier_path = os.path.join(qdir, "brier_results.json")
        brier = json.load(open(brier_path)) if os.path.exists(brier_path) else None
        out = certify_one(results, os.path.join(qdir, f"quantized_adapter_{cfg['current_quant_bits']}bit"),
                          code, grid, args, brier)
        out.update(fisher_dir=args.fisher_dir, delta=args.delta, n_configs=args.n_configs)
        with open(os.path.join(qdir, "preference_results.json"), "w") as f:
            json.dump(out, f, indent=2)
        rows.append(out)

    print(f"{'bits':>4} {'u':>4} {'R_hat':>7} | {'code nats: lamb':>15} {'iso':>8} {'pref':>8} |"
          f" {'bound: lamb':>11} {'iso':>7} {'pref':>7} | {'rho/mean':>8} {'pref gain':>9}")
    for r in rows:
        c, b, i = r["code_nats"], r["bounds"]["zero_one"], r["interpretation"]
        print(f"{r['bits']:>4} {r['u']:>4} {r['empirical_risk']['zero_one']:>7.4f} | "
              f"{c['lamb']:>15.1f} {c['gauss_iso']:>8.1f} {c['gauss_pref']:>8.1f} | "
              f"{b['lamb']:>11.4f} {b['gauss_iso']:>7.4f} {b['gauss_pref']:>7.4f} | "
              f"{i['rho'] / i['mean_eig']:>8.3f} {i['preference_gain_nats']:>9.2f}")


if __name__ == "__main__":
    main()
