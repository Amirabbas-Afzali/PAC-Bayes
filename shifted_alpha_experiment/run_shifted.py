"""
Runner for the shifted-alpha frontier experiment.

    python shifted_alpha_experiment/run_shifted.py --stage checks
    python shifted_alpha_experiment/run_shifted.py --stage pilot
    python shifted_alpha_experiment/run_shifted.py --stage perinstance
    python shifted_alpha_experiment/run_shifted.py --stage shared
    python shifted_alpha_experiment/run_shifted.py --stage all

Instances come from the same SeedSequence scheme as the previous experiment, so
settings A and B here are its generators A and B, and the per-instance stage
reuses exactly the instances stored in
../bon_alpha_experiment/data/instances.npz.
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bon_alpha_experiment"))

from shifted_core import (BUDGETS, OFFSETS, TAUS, ShiftedInstance,       # noqa: E402
                          alpha_grid, dedup, frontier_F, gen_A, gen_B,
                          nondominated, refinement_candidates)

DATA_SEED, BOOT_SEED = 20260930, 20260931
STAGE_ID = {"pilot": 0, "primary": 1, "shared_tuning": 2, "shared_test": 3}
SETTINGS = {"A": dict(cid=0, gen=gen_A, kwargs=dict(n=14, w_min=0.2, a=0.8)),
            "B": dict(cid=1, gen=gen_B, kwargs=dict(n=14, K=3, rho=0.2,
                                                    kappa=0.8))}
RES, FIG, DAT = (os.path.join(HERE, d) for d in ("results", "figures", "data"))
for d in (RES, FIG, DAT):
    os.makedirs(d, exist_ok=True)

REFINE_CAP = 3          # declared compute cap (spec section 4)
FULL_CANDIDATE_IDS = 20  # instances keeping every evaluated pair
REFINE_TOL = 1e-4


def make_instance(setting, stage, iid):
    s = SETTINGS[setting]
    ss = np.random.SeedSequence([DATA_SEED, STAGE_ID[stage], s["cid"], iid])
    return s["gen"](np.random.default_rng(ss), **s["kwargs"])


# --------------------------------------------------------------------------
# per-instance joint search
# --------------------------------------------------------------------------

def search_instance(inst, alphas, offsets, cap=REFINE_CAP, tol=REFINE_TOL):
    """
    Joint (alpha, offset) search with frontier-guided refinement.

    Returns (records, diag) where records maps (alpha, offset) -> {N: (M,L,v)}.
    Refinement inserts alpha midpoints beside nondominated pairs and geometric
    offset midpoints, applies every new alpha at offset zero as well, and stops
    when two consecutive rounds move the expanded frontier by less than `tol`
    on the threshold grid, or at the compute cap.
    """
    rec = {}
    A, D = list(alphas), list(offsets)

    def evaluate(pairs):
        for (a, d) in pairs:
            k = (round(float(a), 12), round(float(d), 12))
            if k not in rec:
                rec[k] = inst.evaluate(k[0], k[1])

    evaluate([(a, d) for a in A for d in D])

    def frontier_vec():
        out = []
        for N in BUDGETS[1:]:
            M = [v[N][0] for v in rec.values()]
            L = [v[N][1] for v in rec.values()]
            out.append(frontier_F(M, L))
        return np.array(out)

    prev = frontier_vec()
    rounds, small, reason = 0, 0, "cap"
    while rounds < cap:
        nd_pairs = set()
        keys = list(rec)
        for N in BUDGETS[1:]:
            M = np.array([rec[k][N][0] for k in keys])
            L = np.array([rec[k][N][1] for k in keys])
            for i in nondominated(M, L):
                nd_pairs.add(keys[i])
        na, nd_off = refinement_candidates(nd_pairs, A, D)
        na = [a for a in na if not any(abs(a - x) < 1e-9 for x in A)]
        nd_off = [d for d in nd_off if not any(abs(d - x) < 1e-12 for x in D)]
        if not na and not nd_off:
            reason = "no_new_candidates"
            break
        # New alphas are applied at the offsets that actually carry
        # nondominated points, plus offset zero so the baseline search stays
        # fair. Crossing every new alpha with all nine offsets multiplies the
        # candidate set by an order of magnitude per round for no frontier gain.
        live = sorted({d for (_, d) in nd_pairs} | {0.0})
        new_pairs = [(a, d) for a in na for d in live]
        new_pairs += [(a, d) for a in A for d in nd_off]     # new offsets, all alphas
        new_pairs += [(a, d) for a in na for d in nd_off]
        evaluate(new_pairs)
        A = sorted(set(A) | set(na))
        D = sorted(set(D) | set(nd_off))
        rounds += 1
        cur = frontier_vec()
        m = np.isfinite(prev) & np.isfinite(cur)
        move = float(np.abs(cur[m] - prev[m]).max()) if m.any() else 0.0
        prev = cur
        small = small + 1 if move < tol else 0
        if small >= 2:
            reason = "converged"
            break

    # boundary diagnostics: does any nondominated pair sit at a grid edge?
    edge_a = edge_d = False
    for N in BUDGETS[1:]:
        keys = list(rec)
        M = np.array([rec[k][N][0] for k in keys])
        L = np.array([rec[k][N][1] for k in keys])
        for i in nondominated(M, L):
            a, d = keys[i]
            edge_a |= a >= max(A) - 1e-9
            edge_d |= d >= max(D) - 1e-12
    diag = dict(rounds=rounds, stop_reason=reason, n_pairs=len(rec),
                n_rankings=inst.n_rankings, alpha_boundary=bool(edge_a),
                offset_boundary=bool(edge_d))
    return rec, diag


def instance_tables(rec, setting, split, iid, full=True):
    """all_candidates rows and per-threshold frontier results."""
    keys = list(rec)
    cand, thr = [], []
    for N in BUDGETS:
        M = np.array([rec[k][N][0] for k in keys])
        L = np.array([rec[k][N][1] for k in keys])
        zero = np.array([k[1] == 0.0 for k in keys])
        nd_e = set(nondominated(M, L).tolist())
        zi = np.nonzero(zero)[0]
        nd_o = set(zi[nondominated(M[zero], L[zero])].tolist())
        # Storing every evaluated pair for every instance would run to ~1e8
        # rows. Full candidate sets are kept for a declared subset of
        # instances; for the rest only frontier members are stored, which is
        # what every downstream table uses.
        want = range(len(keys)) if full else sorted(nd_e | nd_o)
        for i in want:
            k = keys[i]
            row = dict(setting=setting, split=split, instance_id=iid, N=N,
                       alpha=k[0], offset=k[1], M=M[i], L=L[i],
                       on_expanded_frontier=i in nd_e,
                       on_original_frontier=(i in nd_o))
            for u, vu in enumerate(rec[k][N][2]):
                row["v%d" % u] = float(vu)
            cand.append(row)

        Fe, Fo = frontier_F(M, L), frontier_F(M[zero], L[zero])
        # argmax bookkeeping, preferring smaller offset then smaller alpha
        for tau, fe, fo in zip(TAUS, Fe, Fo):
            for fam, F, mask in (("expanded", fe, np.ones_like(zero)),
                                 ("original", fo, zero)):
                if not np.isfinite(F):
                    thr.append(dict(setting=setting, split=split,
                                    instance_id=iid, N=N, tau=float(tau),
                                    family=fam, feasible=False, alpha=np.nan,
                                    offset=np.nan, M=np.nan, L=np.nan))
                    continue
                ok = mask & (L >= tau) & (np.abs(M - F) <= 1e-12)
                j = sorted(np.nonzero(ok)[0],
                           key=lambda i: (keys[i][1], keys[i][0]))[0]
                thr.append(dict(setting=setting, split=split, instance_id=iid,
                                N=N, tau=float(tau), family=fam, feasible=True,
                                alpha=keys[j][0], offset=keys[j][1],
                                M=float(M[j]), L=float(L[j])))
    return cand, thr


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------

def aggregate(thr, B=2000):
    rows = []
    rng = np.random.default_rng(BOOT_SEED)
    piv = thr.pivot_table(index=["setting", "N", "tau", "instance_id"],
                          columns="family", values=["M", "feasible"])
    piv = piv.reset_index()
    for (setting, N, tau), g in piv.groupby([("setting", ""), ("N", ""),
                                             ("tau", "")], sort=False):
        fe = g[("feasible", "expanded")].astype(bool).values
        fo = g[("feasible", "original")].astype(bool).values
        Me = g[("M", "expanded")].values
        Mo = g[("M", "origina" + "l")].values
        joint = fe & fo
        d = Me[joint] - Mo[joint]
        if d.size:
            bs = d[rng.integers(0, d.size, size=(B, d.size))].mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
        else:
            lo = hi = np.nan
        rows.append(dict(setting=setting, N=int(N), tau=float(tau),
                         mean_gain=float(d.mean()) if d.size else np.nan,
                         lo=float(lo), hi=float(hi),
                         n_joint=int(joint.sum()),
                         frac_feasible_expanded=float(fe.mean()),
                         frac_feasible_original=float(fo.mean()),
                         n_expanded_only=int((fe & ~fo).sum()),
                         frac_improved=float(np.mean(d > 1e-4)) if d.size
                         else np.nan,
                         mean_M_expanded=float(Me[joint].mean()) if d.size
                         else np.nan,
                         mean_M_original=float(Mo[joint].mean()) if d.size
                         else np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------

def run_per_instance(settings, n_inst, split, alphas, offsets, tag):
    cand, thr, diag = [], [], []
    t0 = time.time()
    for setting in settings:
        for i in range(n_inst):
            R, w, p = make_instance(setting, "primary", i)
            inst = ShiftedInstance(R, w, p)
            rec, dg = search_instance(inst, alphas, offsets)
            c, t = instance_tables(rec, setting, split, i,
                                   full=(i < FULL_CANDIDATE_IDS))
            cand += c
            thr += t
            diag.append(dict(setting=setting, instance_id=i, **dg))
        print("    setting %s: %d instances  (%5.0fs)"
              % (setting, n_inst, time.time() - t0))
    C = pd.DataFrame(cand)
    T = pd.DataFrame(thr)
    D = pd.DataFrame(diag)
    C.to_csv(os.path.join(RES, "all_candidates%s.csv.gz" % tag), index=False,
             compression="gzip")
    T.to_csv(os.path.join(RES, "instance_threshold_results%s.csv.gz" % tag),
             index=False, compression="gzip")
    D.to_csv(os.path.join(RES, "search_diagnostics%s.csv" % tag), index=False)
    A = aggregate(T)
    A.to_csv(os.path.join(RES, "aggregate_frontier_results%s.csv" % tag),
             index=False)
    print("      -> all_candidates%s.csv.gz (%d rows), aggregate (%d rows)"
          % (tag, len(C), len(A)))
    return C, T, A, D


def run_shared(settings, n_train, n_test, alphas, offsets):
    """
    Choose one (alpha, offset) per (setting, budget, threshold) on training
    instances only, freeze, then evaluate on independent test instances.
    """
    pairs = [(float(a), float(d)) for a in alphas for d in offsets]
    rows, test_rows = [], []
    rng = np.random.default_rng(BOOT_SEED)
    for setting in settings:
        t0 = time.time()
        # training means
        sumM = {N: np.zeros(len(pairs)) for N in BUDGETS}
        sumL = {N: np.zeros(len(pairs)) for N in BUDGETS}
        for i in range(n_train):
            R, w, p = make_instance(setting, "shared_tuning", i)
            inst = ShiftedInstance(R, w, p)
            for j, (a, d) in enumerate(pairs):
                r = inst.evaluate(a, d)
                for N in BUDGETS:
                    sumM[N][j] += r[N][0]
                    sumL[N][j] += r[N][1]
        trM = {N: sumM[N] / n_train for N in BUDGETS}
        trL = {N: sumL[N] / n_train for N in BUDGETS}

        chosen = {}
        for N in BUDGETS:
            for tau in TAUS:
                for fam in ("expanded", "original"):
                    mask = trL[N] >= tau
                    if fam == "original":
                        mask = mask & np.array([d == 0.0 for _, d in pairs])
                    if not mask.any():
                        chosen[(N, float(tau), fam)] = None
                        continue
                    best = trM[N][mask].max()
                    idx = [j for j in np.nonzero(mask)[0]
                           if trM[N][j] >= best - 1e-12]
                    j = sorted(idx, key=lambda j: (pairs[j][1], pairs[j][0]))[0]
                    chosen[(N, float(tau), fam)] = (j, float(trM[N][j]),
                                                    float(trL[N][j]))

        # frozen evaluation on test instances
        need = sorted({chosen[k][0] for k in chosen if chosen[k]})
        testM = {N: np.zeros((n_test, len(pairs))) for N in BUDGETS}
        testL = {N: np.zeros((n_test, len(pairs))) for N in BUDGETS}
        for i in range(n_test):
            R, w, p = make_instance(setting, "shared_test", i)
            inst = ShiftedInstance(R, w, p)
            for j in need:
                a, d = pairs[j]
                r = inst.evaluate(a, d)
                for N in BUDGETS:
                    testM[N][i, j] = r[N][0]
                    testL[N][i, j] = r[N][1]
        for (N, tau, fam), ch in chosen.items():
            if ch is None:
                rows.append(dict(setting=setting, N=N, tau=tau, family=fam,
                                 feasible_train=False, alpha=np.nan,
                                 offset=np.nan, train_M=np.nan, train_L=np.nan,
                                 test_M=np.nan, test_L=np.nan, test_M_lo=np.nan,
                                 test_M_hi=np.nan, frac_test_meeting_tau=np.nan))
                continue
            j, trm, trl = ch
            m, l = testM[N][:, j], testL[N][:, j]
            bs = m[rng.integers(0, n_test, size=(2000, n_test))].mean(axis=1)
            rows.append(dict(setting=setting, N=N, tau=tau, family=fam,
                             feasible_train=True, alpha=pairs[j][0],
                             offset=pairs[j][1], train_M=trm, train_L=trl,
                             test_M=float(m.mean()), test_L=float(l.mean()),
                             test_M_lo=float(np.percentile(bs, 2.5)),
                             test_M_hi=float(np.percentile(bs, 97.5)),
                             frac_test_meeting_tau=float((l >= tau).mean())))
            for i in range(n_test):
                test_rows.append(dict(setting=setting, N=N, tau=tau,
                                      family=fam, instance_id=i,
                                      M=float(m[i]), L=float(l[i])))
        print("    setting %s: train %d / test %d  (%5.0fs)"
              % (setting, n_train, n_test, time.time() - t0))

    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(RES, "shared_selected_parameters.csv"), index=False)
    TT = pd.DataFrame(test_rows)

    # paired test differences, expanded minus original, at each tau and budget
    piv = TT.pivot_table(index=["setting", "N", "tau", "instance_id"],
                         columns="family", values=["M", "L"]).reset_index()
    diffs = []
    for (setting, N, tau), g in piv.groupby([("setting", ""), ("N", ""),
                                             ("tau", "")], sort=False):
        try:
            dM = (g[("M", "expanded")] - g[("M", "original")]).dropna().values
            dL = (g[("L", "expanded")] - g[("L", "original")]).dropna().values
        except KeyError:
            continue
        if dM.size == 0:
            continue
        bs = dM[rng.integers(0, dM.size, size=(2000, dM.size))].mean(axis=1)
        diffs.append(dict(setting=setting, N=int(N), tau=float(tau),
                          mean_dM=float(dM.mean()),
                          lo=float(np.percentile(bs, 2.5)),
                          hi=float(np.percentile(bs, 97.5)),
                          mean_dL=float(dL.mean()),
                          frac_improved=float(np.mean(dM > 1e-4)),
                          n=int(dM.size)))
    D = pd.DataFrame(diffs)
    D.to_csv(os.path.join(RES, "shared_paired_differences.csv"), index=False)
    print("      -> shared_selected_parameters.csv (%d rows)" % len(S))
    return S, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--n-pilot", type=int, default=50)
    ap.add_argument("--n-inst", type=int, default=500)
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=500)
    args = ap.parse_args()

    alphas, offsets = alpha_grid(), OFFSETS
    cfg = dict(python=platform.python_version(), numpy=np.__version__,
               pandas=pd.__version__, budgets=BUDGETS, offsets=offsets,
               n_alpha=len(alphas), alpha_min=float(alphas.min()),
               alpha_max=float(alphas.max()), taus=[0.0, 1.0, 0.01],
               refine_cap=REFINE_CAP, refine_tol=REFINE_TOL,
               data_seed=DATA_SEED, boot_seed=BOOT_SEED,
               comparator="unprocessed reference policy")
    json.dump(cfg, open(os.path.join(HERE, "config.json"), "w"), indent=1)
    print("alpha grid: %d values in [%g, %g];  offsets: %s"
          % (len(alphas), alphas.min(), alphas.max(), offsets))

    t0 = time.time()
    if args.stage in ("pilot", "all"):
        print("\n[pilot] %d instances per setting" % args.n_pilot)
        run_per_instance(["A", "B"], args.n_pilot, "pilot", alphas, offsets,
                         "_pilot")
    if args.stage in ("perinstance", "all"):
        print("\n[per-instance] %d instances per setting" % args.n_inst)
        run_per_instance(["A", "B"], args.n_inst, "primary", alphas, offsets, "")
    if args.stage in ("shared", "all"):
        print("\n[shared] train %d / test %d per setting"
              % (args.n_train, args.n_test))
        run_shared(["A", "B"], args.n_train, args.n_test, alphas, offsets)
    print("\ntotal %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
