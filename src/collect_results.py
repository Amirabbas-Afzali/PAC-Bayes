"""Collect every preference_results.json under a model's experiment folder into one CSV.

    uv run python src/collect_results.py --root experiments/<dataset>/<model> --out summary.csv

One row per (run, bit width): u, n, bits, empirical and test risk, the three code lengths, their
bounds (0-1, and Brier when present), Lamb's own Catoni bound, and the interpretation quantities.
"""

import argparse
import csv
import glob
import json
import os


def rows(root: str):
    for path in sorted(glob.glob(os.path.join(root, "*", "quantized_b_*", "preference_results.json"))):
        with open(path) as f:
            r = json.load(f)
        with open(os.path.join(os.path.dirname(path), "final_results.json")) as f:
            cfg = json.load(f)["config"]
        i = r["interpretation"]
        row = {
            "run": os.path.basename(os.path.dirname(os.path.dirname(path))),
            "u_per_layer": cfg["rank"], "u": r["u"], "n": r["n"], "bits": r["bits"],
            "train_risk": r["empirical_risk"]["zero_one"], "test_risk": r["test_risk"],
            "code_lamb": r["code_nats"]["lamb"], "code_iso": r["code_nats"]["gauss_iso"],
            "code_pref": r["code_nats"]["gauss_pref"],
            "bound_lamb": r["bounds"]["zero_one"]["lamb"],
            "bound_iso": r["bounds"]["zero_one"]["gauss_iso"],
            "bound_pref": r["bounds"]["zero_one"]["gauss_pref"],
            "lamb_catoni": r["lamb_catoni"],
            "rho_over_mean_eig": i["rho"] / i["mean_eig"],
            "prop1_helps": i["prop1_preference_helps"],
            "pref_gain_nats": i["preference_gain_nats"],
            "half_wFw": i["half_wFw"], "norm_w": r["norm_w"],
            "best_eps": r["best_grid_point"]["pref"][0], "best_lam": r["best_grid_point"]["pref"][1],
        }
        held = os.path.join(os.path.dirname(path), "heldout_results.json")
        if os.path.exists(held):
            with open(held) as f:
                h = json.load(f)
            row.update(heldout_risk=h["zero_one"]["risk"], heldout_n=h["zero_one"]["n"],
                       heldout_ci_lo=h["zero_one"]["ci95"][0], heldout_ci_hi=h["zero_one"]["ci95"][1],
                       heldout_brier=h.get("brier", {}).get("risk"))
        brier = r["bounds"].get("brier")
        if brier:
            row.update(brier_train=r["empirical_risk"]["brier"],
                       **{f"brier_bound_{k}": v for k, v in brier.items()})
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    table = sorted(rows(args.root), key=lambda r: (r["u_per_layer"], r["n"], r["bits"]))
    if not table:
        raise SystemExit(f"No preference_results.json under {args.root}")
    fields = list(dict.fromkeys(k for r in table for k in r))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)
    print(f"{len(table)} rows -> {args.out}")
    print(f"{'u':>2} {'n':>6} {'b':>2} {'R_hat':>6} {'test':>6} | {'lamb':>6} {'iso':>6} {'pref':>6}"
          f" | {'gain nats':>9} {'rho/mean':>8} {'held-out':>8}")
    for r in table:
        print(f"{r['u_per_layer']:>2} {r['n']:>6} {r['bits']:>2} {r['train_risk']:>6.3f} "
              f"{r['test_risk'] or float('nan'):>6.3f} | {r['bound_lamb']:>6.3f} {r['bound_iso']:>6.3f} "
              f"{r['bound_pref']:>6.3f} | {r['pref_gain_nats']:>9.2f} {r['rho_over_mean_eig']:>8.3f} "
              f"{r.get('heldout_risk', float('nan')):>8.3f}")


if __name__ == "__main__":
    main()
