"""
Locating the InfAlign parametrization gap.

E0  zero-gap controls           calibrated T, and injective judge
E1  main sweep                  gap vs verifier quality, binary judge (pass@N)
E2  measurability sweep         gap vs judge resolution m (2 .. n)
E3  decomposition               CTRL-class gap vs exp-tilt-family gap
E4  representative frontier     KL vs pass@N curves

Run:  .venv/Scripts/python.exe experiments/run_experiments.py
"""

import json
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import kl
from optimize import solve_pair, solve_exp_tilt
from instances import (binary_judge_instance, graded_instance, calibrated_control,
                       realized_auc, fooler_mass, pass_rate)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
BETAS = np.geomspace(0.004, 1.2, 18)
RESULTS = {}
_CACHE = {}


# --------------------------------------------------------------------------


def frontier(inst, betas=BETAS, n_restarts=12):
    """Sweep beta from strong to weak regularization with warm starts
    (continuation). Both classes are cross-seeded at every beta (see
    optimize.solve_pair), so neither wins by being searched harder."""
    rows = []
    warm_phi, warm_p = None, []
    for beta in sorted(betas, reverse=True):
        p_u, J_u, p_c, J_c, phi, vals = solve_pair(
            inst, beta, n_restarts, warm_phi=warm_phi, warm_p=warm_p)
        warm_phi, warm_p = phi, [p_u]
        p_e, J_e, t_e = solve_exp_tilt(inst, beta)
        rows.append(dict(
            beta=float(beta),
            kl_u=kl(p_u, inst.p_ref), kl_c=kl(p_c, inst.p_ref),
            kl_e=kl(p_e, inst.p_ref),
            win_u=inst.win_rate(p_u), win_c=inst.win_rate(p_c),
            win_e=inst.win_rate(p_e),
            pass_u=pass_rate(inst, p_u), pass_c=pass_rate(inst, p_c),
            pass_e=pass_rate(inst, p_e),
            J_u=J_u, J_c=J_c, J_e=J_e, t_exp=float(t_e),
            J_gap=float(J_u - J_c),
            n_near_optimal=int(np.sum(vals > vals.max() - 1e-7)),
            n_restarts=len(vals),
        ))
    return rows


def bin_frontier(N, auc, seed, n=12, frac_correct=0.4):
    """Cached frontier for a binary-judge instance (E1 and E3 share these)."""
    key = (n, frac_correct, auc, N, seed)
    if key not in _CACHE:
        inst = binary_judge_instance(n=n, frac_correct=frac_correct, auc=auc,
                                     N=N, seed=seed)
        _CACHE[key] = (inst, frontier(inst))
    return _CACHE[key]


def matched_kl_delta(rows, key_a="u", key_b="c", field="win"):
    """Delta(field) of class a over class b at MATCHED KL, restricted to the
    overlap of the two KL ranges. This is the quantity the paper plots."""
    ka = np.array([r["kl_" + key_a] for r in rows])
    fa = np.array([r[field + "_" + key_a] for r in rows])
    kb = np.array([r["kl_" + key_b] for r in rows])
    fb = np.array([r[field + "_" + key_b] for r in rows])
    o = np.argsort(ka)
    ka, fa = ka[o], fa[o]
    lo, hi = max(ka.min(), kb.min()), min(ka.max(), kb.max())
    m = (kb >= lo) & (kb <= hi)
    if m.sum() == 0:
        return 0.0, np.nan
    d = np.interp(kb[m], ka, fa) - fb[m]
    i = int(np.argmax(d))
    return float(d.max()), float(kb[m][i])


# --------------------------------------------------------------------------
# E0
# --------------------------------------------------------------------------

def e0_controls():
    print("\n" + "=" * 74)
    print("E0  ZERO-GAP CONTROLS")
    print("=" * 74)
    rows = []
    for kind in ("bon", "won"):
        for N in (2, 4, 16):
            for seed in range(4):
                pairs = (
                    ("calibrated (rhat==r, 3 judge levels)",
                     calibrated_control(n=12, m_levels=3, N=N, seed=seed, kind=kind)),
                    ("injective judge (m=n)",
                     graded_instance(n=12, m_levels=12, verifier_noise=0.6,
                                     N=N, seed=seed, kind=kind)),
                )
                for name, inst in pairs:
                    for beta in (0.01, 0.1, 0.6):
                        _, Ju, _, Jc, _, _ = solve_pair(inst, beta, 24)
                        rows.append((kind, name, N, seed, beta, Ju - Jc))
    arr = np.array([r[-1] for r in rows])
    for name in sorted(set(r[1] for r in rows)):
        sub = np.array([r[-1] for r in rows if r[1] == name])
        print("  %-42s  n=%4d   max gap = %.3e" % (name, len(sub), sub.max()))
    print("\n  overall max |gap| over %d configs: %.3e" % (len(arr), np.abs(arr).max()))
    RESULTS["E0"] = dict(max_abs_gap=float(np.abs(arr).max()), n_configs=len(arr))
    return np.abs(arr).max()


# --------------------------------------------------------------------------
# E1
# --------------------------------------------------------------------------

def e1_verifier_quality():
    print("\n" + "=" * 74)
    print("E1  BINARY JUDGE (pass@N) -- gap vs verifier quality, at matched KL")
    print("=" * 74)
    aucs = [0.55, 0.65, 0.75, 0.85, 0.95, 0.995]
    Ns = [2, 4, 8, 16]
    seeds = list(range(6))
    table = {}
    print("\n  %3s %7s %10s %9s %7s %8s"
          % ("N", "AUC", "d pass@N", "d win", "at KL", "foolers"))
    for N in Ns:
        for auc in aucs:
            ds, dw, kls, fm = [], [], [], []
            for seed in seeds:
                inst, rows = bin_frontier(N, auc, seed)
                a, k = matched_kl_delta(rows, field="pass")
                b, _ = matched_kl_delta(rows, field="win")
                ds.append(a)
                dw.append(b)
                kls.append(k)
                fm.append(fooler_mass(inst))
            table[(N, auc)] = dict(d_pass=float(np.mean(ds)),
                                   d_pass_sd=float(np.std(ds)),
                                   d_win=float(np.mean(dw)),
                                   kl=float(np.nanmean(kls)),
                                   foolers=float(np.mean(fm)))
            print("  %3d %7.3f %10.4f %9.4f %7.3f %8.3f"
                  % (N, auc, np.mean(ds), np.mean(dw), np.nanmean(kls), np.mean(fm)))
    RESULTS["E1"] = dict(("%s|%s" % k, v) for k, v in table.items())

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for N in Ns:
        y = [table[(N, a)]["d_pass"] for a in aucs]
        e = [table[(N, a)]["d_pass_sd"] / np.sqrt(len(seeds)) for a in aucs]
        ax.errorbar(aucs, y, yerr=e, marker="o", capsize=3, label="N = %d" % N)
    ax.set_xlabel("verifier quality (AUC of selector vs judge)")
    ax.set_ylabel("pass@N gap at matched KL")
    ax.set_title("Parametrization gap of $R=\\Phi(C_{r,\\pi_{ref}})$\n"
                 "binary judge, proxy-selector BoN")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e1_gap_vs_verifier_quality.png"), dpi=150)
    plt.close(fig)
    return table


# --------------------------------------------------------------------------
# E2
# --------------------------------------------------------------------------

def e2_judge_resolution():
    print("\n" + "=" * 74)
    print("E2  MEASURABILITY -- gap vs judge resolution m (n = 12)")
    print("=" * 74)
    n = 12
    ms = [2, 3, 4, 6, 8, 10, 12]
    Ns = [4, 8]
    seeds = list(range(6))
    table = {}
    print("\n  %3s %3s %10s %8s" % ("N", "m", "d win@KL", "sd"))
    for N in Ns:
        for m in ms:
            dw = []
            for seed in seeds:
                inst = graded_instance(n=n, m_levels=m, verifier_noise=0.6,
                                       N=N, seed=seed)
                rows = frontier(inst)
                d, _ = matched_kl_delta(rows, field="win")
                dw.append(d)
            table[(N, m)] = dict(d_win=float(np.mean(dw)), sd=float(np.std(dw)))
            print("  %3d %3d %10.5f %8.5f" % (N, m, np.mean(dw), np.std(dw)))
    RESULTS["E2"] = dict(("%s|%s" % k, v) for k, v in table.items())

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for N in Ns:
        y = [table[(N, m)]["d_win"] for m in ms]
        e = [table[(N, m)]["sd"] / np.sqrt(len(seeds)) for m in ms]
        ax.errorbar(ms, y, yerr=e, marker="s", capsize=3, label="N = %d" % N)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("judge resolution $m$ = # distinct reward values   (n = 12)")
    ax.set_ylabel("win-rate gap at matched KL")
    ax.set_title("Gap vanishes exactly when the judge becomes injective\n"
                 "($m=n$: $\\Phi\\circ C$ can express every reward)")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e2_gap_vs_judge_resolution.png"), dpi=150)
    plt.close(fig)
    return table


# --------------------------------------------------------------------------
# E3 + E4
# --------------------------------------------------------------------------

def e3_decomposition_and_frontier():
    print("\n" + "=" * 74)
    print("E3  DECOMPOSITION -- structural (CTRL) vs family (exp-tilt) gap")
    print("=" * 74)
    seeds = list(range(6))
    rows_out = []
    print("\n  %3s %6s %11s %10s %10s"
          % ("N", "AUC", "unres-CTRL", "CTRL-exp", "unres-exp"))
    for N in (4, 8):
        for auc in (0.75, 0.85, 0.95):
            a, b, c = [], [], []
            for seed in seeds:
                inst, rows = bin_frontier(N, auc, seed)
                a.append(matched_kl_delta(rows, "u", "c", "pass")[0])
                b.append(matched_kl_delta(rows, "c", "e", "pass")[0])
                c.append(matched_kl_delta(rows, "u", "e", "pass")[0])
            rows_out.append(dict(N=N, auc=auc, unres_ctrl=float(np.mean(a)),
                                 ctrl_exp=float(np.mean(b)),
                                 unres_exp=float(np.mean(c))))
            print("  %3d %6.2f %11.4f %10.4f %10.4f"
                  % (N, auc, np.mean(a), np.mean(b), np.mean(c)))
    RESULTS["E3"] = rows_out

    print("\n" + "=" * 74)
    print("E4  REPRESENTATIVE FRONTIER  (n=12, N=8, AUC~0.85, binary judge)")
    print("=" * 74)
    inst = binary_judge_instance(n=12, frac_correct=0.4, auc=0.85, N=8, seed=3)
    rows = frontier(inst, n_restarts=40)
    print("\n  realized AUC = %.3f   fooler mass = %.3f   "
          "pass@1(ref) = %.3f   pass@N(ref) = %.3f"
          % (realized_auc(inst), fooler_mass(inst), inst.p_ref @ inst.r,
             pass_rate(inst, inst.p_ref)))
    print("\n  %7s %7s %7s | %7s %7s | %7s %7s"
          % ("beta", "KL_u", "pass_u", "KL_c", "pass_c", "KL_e", "pass_e"))
    for r in rows:
        print("  %7.4f %7.3f %7.4f | %7.3f %7.4f | %7.3f %7.4f"
              % (r["beta"], r["kl_u"], r["pass_u"], r["kl_c"], r["pass_c"],
                 r["kl_e"], r["pass_e"]))
    RESULTS["E4"] = dict(rows=rows, auc=realized_auc(inst),
                         foolers=fooler_mass(inst),
                         pass1_ref=float(inst.p_ref @ inst.r),
                         passN_ref=pass_rate(inst, inst.p_ref))

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    styles = (("u", "unrestricted (Thm. 1)", "-o"),
              ("c", "CTRL class $\\Phi\\circ C$ (best $\\Phi$)", "-s"),
              ("e", "exp-tilt $\\Phi_t=\\mathrm{sign}(t)e^{tu}$", "-^"))
    for key, lab, st in styles:
        k = np.array([r["kl_" + key] for r in rows])
        p = np.array([r["pass_" + key] for r in rows])
        o = np.argsort(k)
        ax.plot(k[o], p[o], st, ms=4, label=lab)
    ax.axhline(pass_rate(inst, inst.p_ref), color="gray", ls=":", label="reference")
    ax.set_xscale("symlog", linthresh=1e-2)
    ax.set_xlabel("$D_{KL}(\\pi \\Vert \\pi_{ref})$")
    ax.set_ylabel("pass@%d" % inst.N)
    ax.set_title("Best-of-N with a proxy selector\n"
                 "(binary judge, n=12, N=8, verifier AUC 0.85)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e4_frontier.png"), dpi=150)
    plt.close(fig)

    # what the unrestricted policy does that CTRL structurally cannot
    beta = 0.05
    p_u, _, p_c, _, _, _ = solve_pair(inst, beta, 64)
    order = np.argsort(-inst.rhat)
    print("\n  per-response reweighting at beta=%.3f "
          "(sorted by selector score, high to low):" % beta)
    print("  %3s %8s %7s %8s %11s %12s"
          % ("y", "correct", "rhat", "p_ref", "p_CTRL/ref", "p_unres/ref"))
    for y in order:
        print("  %3d %8d %7.2f %8.4f %11.3f %12.3f"
              % (y, int(inst.r[y]), inst.rhat[y], inst.p_ref[y],
                 p_c[y] / inst.p_ref[y], p_u[y] / inst.p_ref[y]))
    RESULTS["E4"]["reweighting"] = dict(
        y=[int(v) for v in order],
        correct=[int(inst.r[y]) for y in order],
        rhat=[float(inst.rhat[y]) for y in order],
        p_ref=[float(inst.p_ref[y]) for y in order],
        ratio_ctrl=[float(p_c[y] / inst.p_ref[y]) for y in order],
        ratio_unres=[float(p_u[y] / inst.p_ref[y]) for y in order])


# --------------------------------------------------------------------------

if __name__ == "__main__":
    t0 = time.time()
    e0_controls()
    e1_verifier_quality()
    e2_judge_resolution()
    e3_decomposition_and_frontier()
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    print("\n\ndone in %.1fs -> %s" % (time.time() - t0, OUT))
