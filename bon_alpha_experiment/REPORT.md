# Results: optimising one parameter of a BoN selector

**Short answer.** Tuning alpha helps, but most of the available gain is already
captured by alpha=1. Against the response-level Nash selector the mean gain in
Nash welfare is about 0.006-0.010 at N=2-4 and decays to 0.0002-0.003 by N=64.
Against the pop selector (alpha=0) and against the pooled-reward selector the
gains are much larger and grow with N, reaching 0.106 and 0.159 for generator A
at N=64. The best alpha depends strongly on conflict: about 0.7 for the
anticorrelated two-type generator, about 0.05 for the milder three-type one.
A single shared alpha transfers to held-out instances at small and moderate
budgets, but its advantage over alpha=1 is no longer distinguishable from zero
at N=32 and N=64.

All numbers below are measured. Environment: Python 3.12, numpy 2.5.2,
scipy 1.18.0, pandas 3.0.6, matplotlib 3.11.1. Total runtime 2442 s.

## Stages completed

Every stage in the specification ran at its specified size: pilot (50),
primary (500), shared tuning (300) and test (500), sensitivity (200 per
condition, 16 conditions). Added on request, not part of the specification:
large response sets, `n` in {32, 64, 128, 256} for both generators, 200
instances each, with per-instance alpha tuning at every budget.

Nothing was omitted.

## Implementation checks

All eighteen Section 10 checks pass (`checks.py`). The ones that actually
constrain the implementation:

- The group formula matches exhaustive enumeration over every sample-index
  sequence for n=3 and N=2,3,4, including tied selectors, to 6.7e-16. Ties are
  split over sampled *positions*, not distinct response identities.
- `p @ C = 0.5` for every type, to 2.2e-16.
- The pop selector maximises population-average win rate among all
  candidate selectors at every budget; the pooled selector maximises expected
  pooled reward. Both hold to 1e-10.
- Identical strict type rankings collapse every selector to one common output.
- The stable log-power-mean score reproduces the direct phi ordering exactly
  (maximum rank deviation 0) across alpha from 0 to 6.
- Re-running with `tie_tol` of 1e-14, 1e-12 and 1e-10 changed no output
  distribution at all: 0 flagged cases, maximum |dq| exactly 0.

No renormalisation beyond exact setting of the final cumulative mass was
needed, and no numerical failures occurred.

## 1. Does the best-found alpha improve on alpha=0 and alpha=1?

Mean paired Delta J gain of `alpha_oracle`, 500 instances, primary stage:

| generator | baseline | N=2 | N=8 | N=32 | N=64 |
|---|---|---|---|---|---|
| A | alpha=0 (pop) | 0.0006 | 0.0312 | 0.0889 | 0.1062 |
| A | alpha=1 (Nash) | 0.0076 | 0.0085 | 0.0038 | 0.0016 |
| A | pool | 0.0037 | 0.0363 | 0.1231 | 0.1593 |
| A | max-min | 0.1146 | 0.1457 | 0.1296 | 0.1257 |
| B | alpha=0 (pop) | 0.0001 | 0.0014 | 0.0040 | 0.0049 |
| B | alpha=1 (Nash) | 0.0063 | 0.0041 | 0.0014 | 0.0007 |
| B | pool | 0.0193 | 0.0461 | 0.0719 | 0.0800 |
| B | max-min | 0.0372 | 0.0406 | 0.0317 | 0.0291 |

The shape matters more than the size. The gain over alpha=1 is largest at small
budgets and shrinks as N grows; the gain over alpha=0 does the opposite. The
two fixed baselines are good in opposite regimes, and the tuned parameter
tracks whichever is better. That is the main thing one scalar buys.

Part of the gain over alpha=0 and alpha=1 is guaranteed by construction,
because both are members of the searched family.

At large n the picture is the same and the gain becomes more reliable rather
than larger. Gain over alpha=1 at N=64: 0.0029 (n=32), 0.0031 (n=64), 0.0025
(n=128), 0.0015 (n=256) for generator A, while the fraction of instances with a
practical gain (>1e-4) rises from 0.64 to 0.93 over the same range.

## 2. Do the gains improve minority or worst-type welfare, and at what cost?

Generator A, 500 instances, N=64. Minority win rate against the unprocessed
reference, then population-average win rate:

| selector | minority WR | mean WR |
|---|---|---|
| pool | 0.195 | 0.794 |
| pop (alpha=0) | 0.265 | 0.805 |
| response-Nash (alpha=1) | 0.463 | 0.774 |
| alpha oracle | 0.456 | 0.776 |
| max-min | 0.664 | 0.663 |

Two things to be careful about here.

The oracle's minority win rate at N=64 is **slightly below** alpha=1's (0.456
vs 0.463) even though its Nash objective is higher. An objective gain does not
imply every welfare metric improves, and this is a concrete instance of that.

The minority stays well below 0.5 under every selector except max-min. Nash
welfare improves, minority harm does not disappear. This is not a no-harm
guarantee.

Cost of the oracle relative to pop: about 2.9 points of population-average win
rate at N=64.

## 3. Does max-min or pool ever beat the family?

On the primary objective, essentially never at large n: the oracle beats
max-min in 100% of large-n instances and beats pool in 99-100%. At n=14 the
oracle beats max-min in 99.4% (A) and 89.0% (B) of instances at N=64.

Where the oracle appears not to "beat" alpha=0 — for example only 21.6% of
B_main instances at N=64 — the remainder are ties, because the oracle selected
alpha at or near 0. The family contains both baselines, so it cannot lose.

Pool is the weakest selector on this objective at high N for generator A, and
its Nash welfare *declines* with budget: 0.296 at N=8 falls to 0.231 at N=64.
This turnover appears at every large n as well (figure 9). More inference
compute under a pooled-reward selector makes Nash welfare worse.

## 4. Does the selected alpha change with budget?

Yes, and for generator A the change is genuine rather than plateau drift.
Median best-found alpha at n=32: 0.14 (N=2), 0.59 (N=4), 0.68 (N=8), 0.67
(N=64). For generator B it stays near zero throughout: 0.00 to 0.12.

Alpha is weakly identified. Hard BoN is piecewise constant in alpha, so
`selected_alphas.csv` records the equivalent-best range along with the
smallest equivalent alpha; the medians above should be read as representatives
of those ranges.

No instance was boundary-limited. The fraction of large-n instance-budget
cells whose best plateau reached alpha_max was 0.0000, so the search range
[0, 32] was adequate and the 48/64 boundary audit never became active.

## 5. Are gains concentrated in high-conflict or imbalanced populations?

Yes, strongly. Median best-found alpha at N=32 across the generator-A grid:

| w_min \ a | 0.0 | 0.4 | 0.8 |
|---|---|---|---|
| 0.10 | 0.06 | 0.46 | 0.72 |
| 0.20 | 0.18 | 0.25 | 0.59 |
| 0.35 | 0.00 | 0.09 | 0.39 |
| 0.50 | 0.00 | 0.00 | 0.06 |

Curvature is worth buying when a small minority wants something the majority
actively disprefers. With no conflict, or with two equal groups, the optimum
sits at or near alpha=0 and the whole exercise is unnecessary.

The homogeneous control behaves exactly as required: for generator B at rho=1,
kappa=0 the oracle's gain over alpha=0 is **0.000000 at every budget**, and no
instance shows a practical gain. When every type shares one ranking, every
selector in the family produces the same output.

## 6. Does a shared alpha generalise to held-out instances?

Partly. Alpha chosen on 300 tuning instances and frozen, evaluated on 500
independent instances:

| condition | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| A: shared alpha | 0.33 | 0.61 | 0.76 | 0.88 | 0.94 | 0.96 |
| A: held-out gain vs alpha=1 | 0.0069 | 0.0069 | 0.0038 | 0.0014 | 0.0003 | 0.0002 |
| A: 95% CI lower bound | 0.0065 | 0.0063 | 0.0030 | 0.0008 | **−0.0001** | **−0.0000** |
| B: shared alpha | 0.01 | 0.12 | 0.15 | 0.32 | 0.77 | 0.79 |
| B: held-out gain vs alpha=1 | 0.0062 | 0.0056 | 0.0033 | 0.0009 | 0.0001 | 0.0001 |
| B: 95% CI lower bound | 0.0057 | 0.0049 | 0.0028 | 0.0003 | **−0.0003** | 0.0000 |

The gain over alpha=1 is clearly positive for N from 2 to 16 and indistinguishable
from zero at N=32 and N=64 in both generators. Against alpha=0 the held-out
gain is large and persists: 0.111 for A at N=64.

These intervals are conditional on the fitted alpha. They do not include the
uncertainty from having collected a different tuning set. This is
within-generator generalisation across instances, not model independence.

## 7. Sensitivity to grid density, boundaries and ties

Tie handling: no sensitivity at all, as reported above.

Search boundaries: no boundary-limited cases.

Grid density: **the search is not certified adequate by the specification's own
criterion.** The Section 8.3 audit on the 20 predetermined instances per
generator (240 instance-budget cells) found **1 cell** where the fixed dense
grid beats the refined search, with a maximum discrepancy of **3.90e-4**. The
threshold in the specification is 1e-6. No cell went the other way.

One cell in 240 is a small failure rate, but 3.9e-4 is within an order of
magnitude of the smallest gains reported in section 1, so the oracle numbers
should be read as a lower bound on what the family can achieve. The fix is to
fold the dense grid into the initial candidate set and rerun; it was not done
here. Per the specification this run is therefore *not* described as a
completed refined search for that one cell. Audit data is in
`results/search_audit.csv`.

## What is not claimed

No global optimality over all nonlinear selectors, and no exact optimality over
all alpha >= 0. `alpha_oracle` is an optimum over the evaluated candidate set
only. Nothing here shows that concavity or Nash welfare universally protects a
minority — section 2 shows it does not. Nothing here is a statement about
model independence, about closeness to a KL-regularised optimal policy, or
about reproducing any previously published table.

The choice of Nash welfare of achieved win rates as the objective is a design
decision fixed before the run, not a claim that it is the correct social
objective.

## Figures

1. `fig1_objective_vs_N.png` — Delta J against budget, all methods, both main generators.
2. `fig2_typeA_welfare.png` — generator A: minority, population-average, worst-type win rates.
3. `fig3_worst_type_B.png` — generator B worst-type welfare.
4. `fig4_selected_alpha.png`, `fig4_selected_alpha_largen.png` — distributions of best-found alpha.
5. `fig5_objective_vs_alpha.png` — the actual piecewise-constant objective for instances 0, 1, 2 at N=4, 16, 64.
6. `fig6_mean_worst_tradeoff.png` — mean against worst-type win rate along the alpha path.
7. `fig7_conflict_sensitivity.png` — minority win rate and paired gain across (w_min, a).
8. `fig8_shared_alpha_heldout.png` — held-out gain of the shared alpha.
9. `fig9_largen_objective_A.png`, `fig9_largen_objective_B.png` — the added large-n conditions.
