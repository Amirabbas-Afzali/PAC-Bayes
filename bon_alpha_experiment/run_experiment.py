"""
Runner for the one-parameter BoN selector experiment.

Stages (spec 6.3, 7):
    0 pilot            50 instances, generators A and B
    1 primary         500 instances, per-instance alpha tuning at every budget
    2 shared_tuning   300 instances, one alpha per (condition, N)
    3 shared_test     500 independent instances, frozen alpha
    4 sensitivity     200 instances per swept condition

Large-n conditions (n in 32, 64, 128, 256) are added to stage 1 as their own
condition IDs; they are an addition to the specification, not part of it.

    python bon_alpha_experiment/run_experiment.py --stage checks
    python bon_alpha_experiment/run_experiment.py --stage pilot
    python bon_alpha_experiment/run_experiment.py --stage primary
    python bon_alpha_experiment/run_experiment.py --stage shared
    python bon_alpha_experiment/run_experiment.py --stage sensitivity
    python bon_alpha_experiment/run_experiment.py --stage largen
    python bon_alpha_experiment/run_experiment.py --stage all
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

from bon_core import (ALPHA_MAX, alpha_score, baseline_scores,            # noqa: E402
                      bon_distribution, calibrate, delta_J, dense_grid,
                      gen_A, gen_B, geometric_mean, group_scores,
                      initial_grid, metrics, shared_grid, type_welfare)

DATA_SEED, BOOT_SEED = 20260930, 20260931
BUDGETS = [1, 2, 4, 8, 16, 32, 64]
OBJ_TOL = 1e-10
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
for d in (RES, FIG, DAT):
    os.makedirs(d, exist_ok=True)

STAGE_ID = {"pilot": 0, "primary": 1, "shared_tuning": 2, "shared_test": 3,
            "sensitivity": 4}


# --------------------------------------------------------------------------
# conditions
# --------------------------------------------------------------------------

def build_conditions():
    C, cid = {}, 0

    def add(name, gen, **kw):
        nonlocal cid
        C[cid] = dict(condition_id=cid, name=name, gen=gen, kwargs=kw)
        cid += 1

    add("A_main", "A", n=14, w_min=0.2, a=0.8)                    # 0
    add("B_main", "B", n=14, K=3, rho=0.2, kappa=0.8)             # 1
    for wm in (0.1, 0.2, 0.35, 0.5):                              # 2..13
        for a in (0.0, 0.4, 0.8):
            add("A_wmin%.2f_a%.1f" % (wm, a), "A", n=14, w_min=wm, a=a)
    add("B_homog", "B", n=14, K=3, rho=1.0, kappa=0.0)            # 14
    add("B_mild", "B", n=14, K=3, rho=0.7, kappa=0.4)             # 15
    add("B_n8", "B", n=8, K=3, rho=0.2, kappa=0.8)                # 16
    add("B_n32", "B", n=32, K=3, rho=0.2, kappa=0.8)              # 17
    for n in (32, 64, 128, 256):                                  # 18..21
        add("A_largen%d" % n, "A", n=n, w_min=0.2, a=0.8)
    for n in (32, 64, 128, 256):                                  # 22..25
        add("B_largen%d" % n, "B", n=n, K=3, rho=0.2, kappa=0.8)
    return C


CONDITIONS = build_conditions()
MAIN = [0, 1]
SENSITIVITY = list(range(2, 18))
LARGEN = list(range(18, 26))


def make_instance(cond, stage_id, instance_id):
    ss = np.random.SeedSequence([DATA_SEED, stage_id, cond["condition_id"],
                                 instance_id])
    rng = np.random.default_rng(ss)
    kw = dict(cond["kwargs"])
    return (gen_A(rng, **kw) if cond["gen"] == "A" else gen_B(rng, **kw))


# --------------------------------------------------------------------------
# per-instance evaluation with an ordering cache
# --------------------------------------------------------------------------

class Instance:
    """Caches everything that does not depend on alpha."""

    def __init__(self, cond, stage_id, instance_id):
        self.cond, self.stage_id, self.iid = cond, stage_id, instance_id
        self.R, self.w, self.p = make_instance(cond, stage_id, instance_id)
        self.C = calibrate(self.R, self.p)
        self.logC = np.log(self.C)
        self.minority = 1 if cond["gen"] == "A" else None
        self._cache = {}
        self._scores = {}
        self.n_orderings = 0
        self.renorm = []

    def scores(self, alpha):
        """alpha_score memoised per instance; the search revisits alphas."""
        a = round(float(alpha), 12)
        s = self._scores.get(a)
        if s is None:
            s = alpha_score(self.logC, self.w, a)
            self._scores[a] = s
        return s

    def eval_scores(self, scores):
        """metrics for every budget, cached on the tie-group signature."""
        order, gstart, ng = group_scores(scores)
        key = (order.tobytes(), gstart.tobytes())
        hit = self._cache.get(key)
        if hit is not None:
            return hit, key
        self.n_orderings += 1
        out = {}
        for N in BUDGETS:
            q = bon_distribution(self.p, order, gstart, N, self.renorm)
            out[N] = metrics(q, self.C, self.w, self.R, self.minority)
            out[N]["q"] = q
        self._cache[key] = out
        return out, key

    def eval_alpha(self, alpha):
        return self.eval_scores(self.scores(alpha))


# --------------------------------------------------------------------------
# alpha search (spec 8.2)
# --------------------------------------------------------------------------

def _plateau_runs(alphas, obj):
    """Maximal contiguous runs within OBJ_TOL of the run's FIRST value."""
    runs, start = [], 0
    for i in range(1, len(obj)):
        if abs(obj[i] - obj[start]) > OBJ_TOL:
            runs.append((start, i - 1))
            start = i
    runs.append((start, len(obj) - 1))
    return runs


def _objective(inst, alphas, N):
    return np.array([inst.eval_alpha(a)[0][N]["dJ"] for a in alphas])


def refine_alpha(inst, N, grid, audit_ordering=True):
    """
    Returns dict with the selected alpha, best objective, plateau range, the
    full candidate set, and audit flags. Hard BoN is piecewise constant in
    alpha, so no smoothness or unimodality is assumed.
    """
    cand = np.array(sorted(set(np.round(grid, 12))))
    obj = _objective(inst, cand, N)

    intervals = []
    for _ in range(2):
        runs = _plateau_runs(cand, obj)
        runs = sorted(runs, key=lambda r: (-obj[r[0]], cand[r[0]]))[:3]
        new, intervals = [], []
        for (i0, i1) in runs:
            lo = cand[max(i0 - 1, 0)]
            hi = cand[min(i1 + 1, len(cand) - 1)]
            lo, hi = max(0.0, lo), min(ALPHA_MAX, hi)
            if hi > lo:
                intervals.append((lo, hi))
                new.append(np.linspace(lo, hi, 41))
        if not new:
            break
        cand = np.array(sorted(set(np.round(np.r_[cand, np.concatenate(new)], 12))))
        obj = _objective(inst, cand, N)

    best = float(obj.max())
    flags = {"boundary_limited": False, "boundary_audited": False,
             "ordering_audit": False}

    # boundary audit (spec 8.2)
    top = cand[obj >= best - OBJ_TOL]
    if top.max() >= ALPHA_MAX - 1e-12:
        flags["boundary_audited"] = True
        extra = np.array([48.0, 64.0])
        eobj = _objective(inst, extra, N)
        cand = np.r_[cand, extra]
        obj = np.r_[obj, eobj]
        if eobj.max() > best + 1e-8:
            best = float(obj.max())
        if obj[np.argmax(cand)] >= best - OBJ_TOL:
            flags["boundary_limited"] = True

    # ordering-boundary audit: bracketed score crossings inside the final
    # refinement intervals. Only adjacent-in-rank pairs can swap, so this is
    # O(n) per step rather than O(n^2).
    if audit_ordering and intervals:
        flags["ordering_audit"] = True
        extra = []
        for (ilo, ihi) in intervals:
            srt = cand[(cand >= ilo) & (cand <= ihi)]
            for i in range(len(srt) - 1):
                a0, a1 = srt[i], srt[i + 1]
                if a1 <= a0:
                    continue
                s0, s1 = inst.scores(a0), inst.scores(a1)
                o0 = np.argsort(s0, kind="stable")
                d0, d1 = np.diff(s0[o0]), np.diff(s1[o0])
                swap = np.nonzero((d0 > 0) & (d1 < 0))[0]
                for j in swap[:2]:
                    y, z = o0[j], o0[j + 1]
                    lo, hi = a0, a1
                    for _ in range(40):
                        mid = 0.5 * (lo + hi)
                        if inst.scores(mid)[z] - inst.scores(mid)[y] < 0:
                            lo = mid
                        else:
                            hi = mid
                    extra.extend([0.5 * (lo + hi), lo, hi])
        if extra:
            ex = np.array(sorted(set(np.round(extra, 12))))
            eobj = _objective(inst, ex, N)
            cand = np.r_[cand, ex]
            obj = np.r_[obj, eobj]
            best = float(max(best, obj.max()))

    o = np.argsort(cand)
    cand, obj = cand[o], obj[o]
    eq = cand[obj >= best - OBJ_TOL]
    return dict(alpha=float(eq.min()), best_obj=best,
                chosen_obj=float(obj[np.argmin(np.abs(cand - eq.min()))]),
                eq_lo=float(eq.min()), eq_hi=float(eq.max()),
                n_candidates=int(cand.size), **flags)


# --------------------------------------------------------------------------
# one instance, all methods
# --------------------------------------------------------------------------

def run_instance(cond, stage, instance_id, grid, audit_ordering=True,
                 collect_candidates=False):
    inst = Instance(cond, STAGE_ID[stage], instance_id)
    bl = baseline_scores(inst.C, inst.logC, inst.w, inst.R)
    rows, trows, arows, crows = [], [], [], []
    ident = dict(stage=stage, condition_id=cond["condition_id"],
                 condition=cond["name"], instance_id=instance_id)

    def emit(method, N, m, alpha=np.nan):
        rows.append(dict(ident, method=method, N=N, alpha=alpha,
                         dJ=m["dJ"], GM=m["GM"], v_bar=m["v_bar"],
                         v_min=m["v_min"], v_minority=m["v_minority"],
                         harmed_weight=m["harmed_weight"],
                         shortfall=m["shortfall"],
                         pooled_reward=m["pooled_reward"]))
        for u, vu in enumerate(m["v"]):
            trows.append(dict(ident, method=method, N=N, type_id=u,
                              weight=float(inst.w[u]), v=float(vu),
                              is_minority=bool(inst.minority == u)))

    for N in BUDGETS:
        emit("reference", N, metrics(inst.p, inst.C, inst.w, inst.R, inst.minority))
    for name, s in bl.items():
        res, _ = inst.eval_scores(s)
        for N in BUDGETS:
            emit(name, N, res[N])

    for N in BUDGETS:
        if N == 1:
            sel = dict(alpha=0.0, best_obj=0.0, chosen_obj=0.0, eq_lo=0.0,
                       eq_hi=float(ALPHA_MAX), n_candidates=0,
                       boundary_limited=False, boundary_audited=False,
                       ordering_audit=False)
        else:
            sel = refine_alpha(inst, N, grid, audit_ordering)
        res, _ = inst.eval_alpha(sel["alpha"])
        emit("alpha_oracle", N, res[N], sel["alpha"])
        arows.append(dict(ident, N=N, **sel, n_orderings=inst.n_orderings))

    if collect_candidates:
        for a in grid:
            res, _ = inst.eval_alpha(a)
            for N in BUDGETS:
                crows.append(dict(ident, N=N, alpha=float(a),
                                  search_phase="initial_grid",
                                  dJ=res[N]["dJ"], GM=res[N]["GM"],
                                  v_bar=res[N]["v_bar"], v_min=res[N]["v_min"]))

    return rows, trows, arows, crows, inst


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------

def run_stage(stage, cond_ids, n_inst, grid, audit=True, audit_ids=(),
              tag=None, verbose=True, save_instances=None):
    M, T, A, Cd = [], [], [], []
    store = {} if save_instances else None
    t0 = time.time()
    for cid in cond_ids:
        cond = CONDITIONS[cid]
        for i in range(n_inst):
            rows, trows, arows, crows, inst = run_instance(
                cond, stage, i, grid, audit_ordering=audit,
                collect_candidates=(i in audit_ids))
            M += rows
            T += trows
            A += arows
            Cd += crows
            if store is not None:
                k = "%s_c%d_i%d" % (stage, cid, i)
                store[k + "_R"] = inst.R
                store[k + "_w"] = inst.w
                store[k + "_p"] = inst.p
        if verbose:
            print("    %-16s %4d instances  (%5.0fs)"
                  % (cond["name"], n_inst, time.time() - t0))
    if store is not None:
        np.savez_compressed(os.path.join(DAT, save_instances), **store)
        print("      -> data/%s  (%d instances)"
              % (save_instances, len(store) // 3))
    return (pd.DataFrame(M), pd.DataFrame(T), pd.DataFrame(A),
            pd.DataFrame(Cd))


def shared_alpha_stage(cond_ids, n_tune, n_test):
    grid = shared_grid()
    tune_rows, test_rows, chosen = [], [], []
    for cid in cond_ids:
        cond = CONDITIONS[cid]
        t0 = time.time()
        # tuning: mean per-instance Delta J on the fixed common grid
        acc = np.zeros((len(grid), len(BUDGETS)))
        for i in range(n_tune):
            inst = Instance(cond, STAGE_ID["shared_tuning"], i)
            for ai, a in enumerate(grid):
                res, _ = inst.eval_alpha(a)
                for ni, N in enumerate(BUDGETS):
                    acc[ai, ni] += res[N]["dJ"]
        acc /= n_tune
        for ni, N in enumerate(BUDGETS):
            col = acc[:, ni]
            best = col.max()
            a_hat = float(grid[np.nonzero(col >= best - OBJ_TOL)[0][0]])
            chosen.append(dict(condition_id=cid, condition=cond["name"], N=N,
                               alpha_shared=a_hat, mean_tune_dJ=float(best),
                               n_tune=n_tune))
            tune_rows.append(dict(condition_id=cid, condition=cond["name"],
                                  N=N, alpha=a_hat, mean_dJ=float(best)))
        amap = {r["N"]: r["alpha_shared"] for r in chosen
                if r["condition_id"] == cid}
        # frozen evaluation on independent test instances
        for i in range(n_test):
            inst = Instance(cond, STAGE_ID["shared_test"], i)
            ident = dict(stage="shared_test", condition_id=cid,
                         condition=cond["name"], instance_id=i)
            bl = baseline_scores(inst.C, inst.logC, inst.w, inst.R)
            for name, s in bl.items():
                res, _ = inst.eval_scores(s)
                for N in BUDGETS:
                    m = res[N]
                    test_rows.append(dict(ident, method=name, N=N,
                                          alpha=np.nan, dJ=m["dJ"], GM=m["GM"],
                                          v_bar=m["v_bar"], v_min=m["v_min"],
                                          v_minority=m["v_minority"]))
            for N in BUDGETS:
                res, _ = inst.eval_alpha(amap[N])
                m = res[N]
                test_rows.append(dict(ident, method="alpha_shared", N=N,
                                      alpha=amap[N], dJ=m["dJ"], GM=m["GM"],
                                      v_bar=m["v_bar"], v_min=m["v_min"],
                                      v_minority=m["v_minority"]))
        print("    %-16s tune %d / test %d  (%5.0fs)"
              % (cond["name"], n_tune, n_test, time.time() - t0))
    return (pd.DataFrame(chosen), pd.DataFrame(test_rows))


# --------------------------------------------------------------------------
# statistics (spec 11)
# --------------------------------------------------------------------------

def bootstrap_summary(df, metrics_list=("dJ", "GM", "v_bar", "v_min",
                                        "v_minority"), B=2000):
    out = []
    rng = np.random.default_rng(BOOT_SEED)
    for (stage, cid, cond), g in df.groupby(["stage", "condition_id",
                                             "condition"], sort=False):
        ids = np.sort(g["instance_id"].unique())
        idx = {v: k for k, v in enumerate(ids)}
        boot = rng.integers(0, len(ids), size=(B, len(ids)))   # shared pairing
        for N, gn in g.groupby("N", sort=False):
            for method, gm in gn.groupby("method", sort=False):
                a = np.full(len(ids), np.nan)
                for met in metrics_list:
                    if met not in gm:
                        continue
                    a[:] = np.nan
                    a[[idx[v] for v in gm["instance_id"]]] = gm[met].values
                    if np.all(np.isnan(a)):
                        continue
                    bs = np.nanmean(a[boot], axis=1)
                    out.append(dict(stage=stage, condition_id=cid,
                                    condition=cond, method=method, N=N,
                                    metric=met, mean=float(np.nanmean(a)),
                                    lo=float(np.percentile(bs, 2.5)),
                                    hi=float(np.percentile(bs, 97.5)),
                                    n_instances=int(np.sum(~np.isnan(a)))))
    return pd.DataFrame(out)


def paired_differences(df, baselines=("pop_alpha0", "response_nash_alpha1",
                                      "pool", "max_min"),
                       target="alpha_oracle",
                       metrics_list=("dJ", "v_min", "v_minority", "v_bar"),
                       B=2000):
    out = []
    rng = np.random.default_rng(BOOT_SEED)
    for (stage, cid, cond), g in df.groupby(["stage", "condition_id",
                                             "condition"], sort=False):
        ids = np.sort(g["instance_id"].unique())
        boot = rng.integers(0, len(ids), size=(B, len(ids)))
        for N, gn in g.groupby("N", sort=False):
            piv = gn.pivot_table(index="instance_id", columns="method",
                                 values=list(metrics_list))
            if target not in piv.columns.get_level_values(1):
                continue
            for base in baselines:
                if base not in piv.columns.get_level_values(1):
                    continue
                for met in metrics_list:
                    try:
                        d = (piv[(met, target)] - piv[(met, base)]).values
                    except KeyError:
                        continue
                    d = d[~np.isnan(d)]
                    if d.size == 0:
                        continue
                    bs = d[boot[:, :d.size]].mean(axis=1)
                    out.append(dict(stage=stage, condition_id=cid,
                                    condition=cond, N=N, method=target,
                                    baseline=base, metric=met,
                                    mean_diff=float(d.mean()),
                                    lo=float(np.percentile(bs, 2.5)),
                                    hi=float(np.percentile(bs, 97.5)),
                                    frac_improved=float(np.mean(d > 1e-8)),
                                    frac_practical=float(np.mean(d > 1e-4)),
                                    n_instances=int(d.size)))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------

def save(df, name):
    if len(df) == 0:
        return
    path = os.path.join(RES, name)
    if path.endswith(".gz"):
        df.to_csv(path, index=False, compression="gzip")
    else:
        df.to_csv(path, index=False)
    print("      -> %s  (%d rows)" % (name, len(df)))


def append(name, df):
    if len(df) == 0:
        return
    path = os.path.join(RES, name)
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old[~old.set_index(["stage", "condition_id"]).index.isin(
            df.set_index(["stage", "condition_id"]).index)], df],
            ignore_index=True)
    save(df, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--n-pilot", type=int, default=50)
    ap.add_argument("--n-primary", type=int, default=500)
    ap.add_argument("--n-tune", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--n-sens", type=int, default=200)
    ap.add_argument("--n-largen", type=int, default=200)
    ap.add_argument("--no-ordering-audit", action="store_true")
    args = ap.parse_args()

    json.dump({str(k): v for k, v in CONDITIONS.items()},
              open(os.path.join(HERE, "condition_ids.json"), "w"), indent=1)
    diag = dict(python=platform.python_version(), numpy=np.__version__,
                pandas=pd.__version__, budgets=BUDGETS,
                data_seed=DATA_SEED, boot_seed=BOOT_SEED,
                alpha_max=ALPHA_MAX, obj_tol=OBJ_TOL,
                ordering_audit=not args.no_ordering_audit, stages={})

    grid = initial_grid()
    audit = not args.no_ordering_audit
    want = args.stage
    t00 = time.time()

    if want in ("pilot", "all"):
        print("\n[pilot] 50 instances, generators A and B")
        M, T, A, _ = run_stage("pilot", MAIN, args.n_pilot, grid, audit)
        save(M, "pilot_method_metrics.csv")
        save(A, "pilot_selected_alphas.csv")
        diag["stages"]["pilot"] = dict(n=args.n_pilot, seconds=time.time() - t00)

    if want in ("primary", "all"):
        print("\n[primary] %d instances, generators A and B" % args.n_primary)
        t0 = time.time()
        M, T, A, Cd = run_stage("primary", MAIN, args.n_primary, grid, audit,
                                audit_ids=set(range(20)),
                                save_instances="instances.npz")
        save(M, "method_metrics.csv")
        save(T, "type_metrics.csv")
        save(A, "selected_alphas.csv")
        save(Cd, "candidates.csv.gz")
        save(bootstrap_summary(M), "summary.csv")
        save(paired_differences(M), "paired_differences.csv")
        diag["stages"]["primary"] = dict(n=args.n_primary,
                                         seconds=time.time() - t0)

    if want in ("largen", "all"):
        print("\n[large-n] %d instances per condition, n in 32/64/128/256"
              % args.n_largen)
        t0 = time.time()
        M, T, A, _ = run_stage("primary", LARGEN, args.n_largen, grid, audit,
                               save_instances="instances_largen.npz")
        save(M, "largen_method_metrics.csv")
        save(T, "largen_type_metrics.csv")
        save(A, "largen_selected_alphas.csv")
        save(bootstrap_summary(M), "largen_summary.csv")
        save(paired_differences(M), "largen_paired_differences.csv")
        diag["stages"]["largen"] = dict(n=args.n_largen,
                                        seconds=time.time() - t0)

    if want in ("sensitivity", "all"):
        print("\n[sensitivity] %d instances per condition" % args.n_sens)
        t0 = time.time()
        M, T, A, _ = run_stage("sensitivity", SENSITIVITY, args.n_sens, grid,
                               audit)
        save(M, "sensitivity_method_metrics.csv")
        save(A, "sensitivity_selected_alphas.csv")
        save(bootstrap_summary(M), "sensitivity_summary.csv")
        save(paired_differences(M), "sensitivity_paired_differences.csv")
        diag["stages"]["sensitivity"] = dict(n=args.n_sens,
                                             seconds=time.time() - t0)

    if want in ("shared", "all"):
        print("\n[shared alpha] tune %d / test %d" % (args.n_tune, args.n_test))
        t0 = time.time()
        ch, te = shared_alpha_stage(MAIN, args.n_tune, args.n_test)
        save(ch, "shared_alphas.csv")
        save(te, "shared_test_metrics.csv")
        save(bootstrap_summary(te), "shared_test_summary.csv")
        save(paired_differences(te, target="alpha_shared"),
             "shared_paired_differences.csv")
        diag["stages"]["shared"] = dict(n_tune=args.n_tune, n_test=args.n_test,
                                        seconds=time.time() - t0)

    diag["total_seconds"] = time.time() - t00
    json.dump(diag, open(os.path.join(RES, "diagnostics.json"), "w"), indent=1)
    print("\ntotal %.0fs" % diag["total_seconds"])


if __name__ == "__main__":
    main()
