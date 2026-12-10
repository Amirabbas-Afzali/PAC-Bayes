# Results: shifted-alpha selector frontier

**Short answer: the offset buys almost nothing.** The original alpha family
already captures nearly all of the mean-versus-worst-type trade-off in both
settings. In the high-conflict two-type setting the expanded family gains at
most about 0.3 percentage points of population-average win rate at matched
worst-type protection, and typically 0.1 to 0.2. In the three-type setting the
gain is indistinguishable from zero almost everywhere.

One important qualification, stated up front: **for setting A the search
boundary is not resolved.** Extending the offset grid to 100 and alpha to 256
adds frontier gains of the same order as the entire measured effect. The
setting-A numbers below should therefore be read as a lower bound on what the
expanded family can do, not as a converged answer. For setting B the extension
adds nothing and the null result is solid.

Environment: Python 3.12, numpy 2.5.2, scipy 1.18.0, pandas 3.0.6. Main run
2337 s, boundary probe 460 s.

## What ran

Instances are drawn from the same `SeedSequence` scheme as the preceding
experiment, so settings A and B here are exactly its generators A and B, and
the per-instance stage reuses the same instances. The exact tie-aware BoN
evaluator and half-tie calibration are reused unchanged from
`../bon_alpha_experiment/bon_core.py`.

- Pilot: 50 instances per setting.
- Per-instance: 500 instances per setting, joint (alpha, offset) search with
  frontier-guided refinement, budgets 1 to 64.
- Shared parameters: 300 training and 500 independent test instances per
  setting.
- Boundary probe: 60 instances per setting with extended grids.

Alpha grid: 112 values spanning 0 to 64, the union of the specified grid with
the previous experiment's. Offsets: 0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3.

## Correctness checks

All nine Section 11 checks pass (`checks_shifted.py`):

- Offset zero reproduces the original implementation's ordering exactly,
  maximum rank deviation 0, across alpha from 0 to 64.
- Alpha zero is offset-invariant to 0.00e+00 in both M and L, for every offset
  and budget, as the family requires.
- N=1 gives welfare 1/2 for every type, to 3.3e-16.
- Every output distribution is nonnegative and sums to one to 4.4e-16.
- A constant selector returns the reference at every budget.
- The expanded frontier is never below the baseline at jointly feasible
  thresholds: minimum gap 0.00e+00 over 459 checked thresholds.
- Tie-breaking matches exhaustive enumeration over sample-index sequences to
  6.7e-16.
- Tie tolerance 1e-14 / 1e-12 / 1e-10 changes no output distribution at all:
  0 flagged, maximum |dq| exactly 0.

## 1. Per-instance capacity

Mean paired frontier gain `dF_N(tau)`, 500 instances per setting, at
thresholds where most instances are jointly feasible:

Setting A (two types, weights 0.8/0.2, correlation −0.8):

| tau | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| 0.40 | 0.00056 | 0.00206 | 0.00153 | 0.00103 | 0.00048 | 0.00048 |
| 0.45 | 0.00190 | 0.00271 | 0.00155 | 0.00076 | 0.00045 | 0.00008 |
| 0.50 | 0.00179 | 0.00214 | 0.00143 | 0.00063 | 0.00042 | 0.00010 |
| 0.55 | 0.00245 | 0.00268 | 0.00147 | 0.00077 | 0.00023 | 0.00010 |
| 0.60 | — | 0.00308 | 0.00189 | 0.00102 | 0.00021 | 0.00010 |

Setting B (three types, rho=0.2, kappa=0.8):

| tau | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| 0.50 | 0.00001 | 0.00005 | 0.00009 | 0.00006 | 0.00003 | 0.00000 |
| 0.55 | 0.00017 | 0.00014 | 0.00010 | 0.00004 | 0.00001 | 0.00000 |
| 0.60 | 0.00026 | 0.00018 | 0.00011 | 0.00006 | 0.00000 | 0.00000 |

The largest mean gain anywhere in either setting is **0.00348**, at setting A,
N=4, tau=0.67. The bootstrap lower bound is above zero in 608 of 1084
threshold-budget cells, so these gains are statistically real. They are also
small enough to be irrelevant for most purposes, which is the more useful
statement.

The gain is largest at small budgets and decays with N. At N=64 it is below
0.0005 everywhere in setting A and below 0.0001 in setting B. Fraction of
instances with a strict gain above 1e-4 reaches 0.73 at setting A, N=4,
tau=0.60, but falls below 0.05 at N=64.

These curves average per-instance optimised results. Each threshold uses the
jointly feasible subset, and those subsets differ across thresholds, so the
aggregate curve is not the frontier of any single deployable selector.

## 2. Feasibility

The offset changes which protection levels are reachable, but barely. Across
all thresholds and budgets there are 108 cells with at least one
expanded-only-feasible instance, and 239 such instance-level cases in total,
out of 1084 populated cells covering 500 instances each. In the feasibility
panel of figure 2 the expanded and original curves lie on top of one another.

No infeasible value was replaced by zero or dropped; counts are in
`aggregate_frontier_results.csv`.

## 3. Shared parameters on held-out instances

Setting A: the held-out gain in test mean win rate is positive and separated
from zero at some threshold-budget combinations — for example 0.00204 at
tau=0.40, N=16, with lower bound 0.00109, and 0.00293 at tau=0.45, N=16 — and
zero or slightly negative at others, such as −0.00036 at tau=0.45, N=64 with
lower bound −0.00132. The largest held-out gain anywhere is 0.00546. The
bootstrap lower bound is above zero in 160 of 845 cells.

Setting B: the held-out difference is **exactly zero at every threshold and
budget**, because the training selection chooses (alpha=0, offset=0) at every
feasible threshold. Mean worst-type welfare under the population-average
selector is already 0.652 in training, so the protection constraint never
binds below tau=0.65 and the offset is never called on.

Two cautions that matter for reading these numbers. The training constraint is
on the **average** of per-instance worst-type win rates, not a per-instance
guarantee: for setting A at N=16, only about 51% of test instances actually
achieve `L_i >= tau`. And the test intervals are conditional on the one fitted
parameter pair; they do not include the uncertainty from having drawn a
different training set.

## 4. Search diagnostics and the unresolved boundary

Refinement rounds: 617 of 1000 instances converged under the stopping rule,
383 hit the declared cap of 3 rounds. Mean evaluated pairs per instance: 17502
for setting A, 3826 for setting B; distinct rankings: 83 and 40.

A nondominated pair sat at the largest searched offset in 89.6% of setting-A
instances and 42.2% of setting-B instances, and at the largest alpha in 39.6%
and 6.6%.

Part of this is structural rather than a search failure. As the offset grows,
`log(c+delta) = log delta + c/delta + O(delta^-2)`, so the ordering converges
to that of `sum_u w_u c_u`, the population-average selector — which is the
alpha=0 member already present in the original family. Measured rank
correlation with the pop ordering rises monotonically to 1.000 as delta goes
to 100, at every alpha tested.

But the approach path is not empty, and the probe shows the boundary is not
resolved for setting A. Extending offsets to 10, 30, 100 and alpha to 128, 256
gives, per instance, a mean maximum frontier gain of:

| setting | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| A | 0.00128 | 0.00165 | 0.00148 | 0.00144 | 0.00190 | 0.00001 |
| B | 0.00006 | 0.00002 | 0.00002 | 0.00004 | 0.00001 | 0.00000 |

For setting A that is the same order as the whole effect reported in section 1,
with a largest single-instance gain of 0.106 and 24 thresholds made newly
feasible. **Setting A therefore has unresolved boundary dependence** and its
gains are a lower bound. For setting B the extension adds at most 6e-5, so the
null result there is not a boundary artefact.

## 5. Conclusions

Per-instance capacity and shared-parameter transfer are different questions and
they give the same answer here, at different magnitudes.

The exact expanded optimum cannot be worse than the original at a jointly
feasible threshold, because the original is the offset-zero slice. What the
experiment measures is whether the extra dimension is *worth* anything, and in
these two settings it is not: at most about 0.3 percentage points of mean win
rate at matched protection in the high-conflict setting, and nothing
measurable in the milder one.

The one place the offset does something structurally is feasibility — it
occasionally reaches protection levels the original family cannot — but that
happened in 239 instance-cases out of many tens of thousands.

Read together with the preceding experiment, the picture is consistent: within
this selector family, curvature is the parameter that matters and it is
adequately controlled by alpha alone. A worst-type win rate of 1/2 means parity
in this win-rate metric, not equality of expected cardinal rewards.

## Files

`results/all_candidates.csv.gz` (frontier members for all instances, every
evaluated pair for instances 0-19 per setting — storing every pair for every
instance would run to roughly 1e8 rows),
`results/instance_threshold_results.csv.gz`,
`results/aggregate_frontier_results.csv`,
`results/shared_selected_parameters.csv`,
`results/shared_paired_differences.csv`,
`results/search_diagnostics.csv`, `results/boundary_probe.csv`.

Figures: `fig1_representative_frontiers.png` (instances 0, 1, 2, chosen before
any gain was inspected), `fig2_gain_vs_threshold.png`,
`fig3_selected_parameters.png`, `fig4_heldout_tradeoffs.png`. Attainable points
are drawn as markers and steps; nothing is convexified.
