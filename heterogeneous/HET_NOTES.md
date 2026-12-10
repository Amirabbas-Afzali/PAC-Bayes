# Inference-aware alignment under heterogeneous preferences

Working notes. Companion to `../NOTES.md` (the homogeneous measurability
result). Code and results in this folder.

Objective throughout — InfAlign Def. 5 with a population in place of a single
judge:

```
J(π) = Σ_u w_u · W_{r_u}^T(π ≻ π_ref) − β·KL(π ‖ π_ref)
```

---

## 1. Proposition — average the calibrations, don't calibrate the average

For `T = identity` the objective is linear in `π` with coefficient
`c(y) = Σ_u w_u C_{r_u,π_ref}(y)`, so

```
R*(y) = Σ_u w_u C_{r_u, π_ref}(y) = C_avg(y),     π* ∝ π_ref · exp(R*/β)
```

Two lines, and it's the heterogeneous analogue of InfAlign's Corollary 1.
Verified numerically against a 40-restart solver over 54 configurations
(`U ∈ {2,3,5}`, `ρ ∈ {0,0.5}`, scale spread `∈ {0,0.8}`, `β ∈ {0.02,0.15,0.8}`)
— the closed form was never beaten.

**The key point is what `R*` is _not_.** Training one reward model on pooled
preferences gives (approximately) `r̄ = Σ_u w_u r_u`, and the recipe then
calibrates *that*: `C_bar = C_{r̄,π_ref}`. These differ:

| | `r₁` | `r₂` | `r̄` | `C_bar` | `C_avg` |
|---|---|---|---|---|---|
| a | 10 | 0 | 5.0 | 0.75 | 0.50 |
| b | 0 | 1 | 0.5 | 0.25 | 0.50 |

`C_bar` strongly prefers `a`; `C_avg` is indifferent. Type 1's reward *scale*
is doing all the work in `r̄`. Since calibration kills monotone transforms
(InfAlign Lemma 3), **`C_avg` is invariant to per-type rescaling and `r̄` is
not** — the classical cardinal-vs-ordinal split, sitting inside InfAlign's own
machinery. Using `C_bar` instead of `C_avg` cost up to **0.089** in objective
in direct comparison at `T = identity`.

### 1a. CORRECTION — `C_avg` is their Normalized Borda Count

**`C_avg` is not a new object.** It is Shirali et al. Definition 4.1, the
Normalized Borda Count `NBC(y|x) = E_{y'∼D} Pr(y ≻ y' | x; r)`, with `D = π_ref`.
Everything above is a rederivation of NBC from the inference-time direction.
Their Proposition 4.2 further shows DPO's induced reward is *ordinally
consistent* with NBC, and that IPO optimizes NBC outright.

An earlier version of these notes proposed targeting `C_avg` **because** it is
a linear functional of the observed labels (`C_{r_u,π_ref}(y) = P_{z∼π_ref}(y ≻ z | u)`
is a preference probability, so no link function or `σ⁻¹` is needed), and hoped
this would sidestep the `|U| ≥ 4` degeneracy. That proposal is void, on three
counts:

1. **It is not new.** NBC's learnability from anonymous data is exactly what
   DPO/IPO already exploit.
2. **It is the paper's target of criticism, not its solution.** §4.3 documents
   NBC's pathologies: *mediocrity promotion*, *sensitivity to the alternatives
   distribution `D`* which persists at infinite data and full coverage,
   minority suppression and IIA violation (Appendix A). On real Pew survey data
   a 0.2-TV shift in `D` flips NBC's top choice, and across 19 surveys rankings
   change in 20% of cases.
3. **Category error on the degeneracy.** Theorem 6.2's `|U| > 3` result lives
   in the *maximum annotator information* setting (§6: one label per type per
   sample). NBC needs no annotator information at all — it is the anonymous-data
   target of §4. The two are not in the same regime, so NBC cannot dissolve
   Theorem 6.2. Separately, Proposition 5.1 proves the user-weighted
   expected-reward ranking is **not learnable** without annotator information,
   for any continuous preference model. There is no escape hatch here.

What survives is the *connection*, and it is sharper than the original claim —
see §4a.

---

## 2. H1 — Theorem 2's transferability degrades

InfAlign Thm. 2 (the model-agnostic property) says the win-rate/KL tradeoff is
independent of `r` and `π_ref` for a calibrated procedure, which is what
licenses tuning `Φ` on a toy model and deploying it on the real one.

Testing this by asking "is `R*` a function of `C_bar`?" is **meaningless in a
finite space** — `C_bar` is injective there, so every reward is a function of
it. (First attempt did exactly this and produced an unstable statistic driven
by two outliers. Recorded here so it isn't repeated.)

The meaningful test is the transfer itself: fit `Φ` on population A, deploy on
population B, measure B's win-rate loss against its own optimum at matched KL.
`N = 8`, 8 populations per condition, all 56 ordered pairs:

| population type | mean loss | s.e.m. | median | worst |
|---|---|---|---|---|
| homogeneous (ρ=1.0) | 0.0206 | 0.0049 | **3e-06** | 0.1235 |
| mild (ρ=0.7) | 0.0592 | 0.0184 | 0.0062 | 0.5631 |
| strong (ρ=0.2) | 0.0838 | 0.0185 | 0.0155 | 0.5246 |

The homogeneous median is **3e-06**, i.e. numerically zero — `Φ` transfers
between homogeneous populations *for the typical pair*, as Thm. 2 states. Under
heterogeneity the median rises three orders of magnitude and the mean
quadruples.

> Earlier versions of this table and of `report.tex` said the homogeneous
> median was "exactly zero". It is 3e-06. Correct to 4 dp, but "exactly" was an
> overclaim and is worth not repeating — the tail matters here.

Note the heavy tail: the mean is driven by a minority of population pairs where
transfer fails badly (worst case > 0.5), while the typical pair loses little —
and even at ρ=1 the worst pair loses 0.1235. The honest claim is
*"transferability is no longer guaranteed and fails badly on a non-trivial
fraction of populations,"* not *"transfer always fails."* The nonzero
homogeneous mean is finite-`n` discretization — Thm. 2 assumes continuous
language models.

**Figure: `results/h1_transfer.png`** (bar chart, mean ± s.e.m., median
diamonds), written by `h1_transfer.py`.

> **Filename collision — fixed, worth remembering.** `h1_transfer.py` and
> `run_het.py:h1_transferability()` both used to write
> `results/h1_transferability.png`, so whichever ran last silently won and the
> figure on disk was the *superseded* spread statistic while the table beside
> it was the transfer test. The two now write `h1_transfer.png` and
> `h1_spread_SUPERSEDED.png` respectively. Two scripts measuring different
> things must never share an output path; nothing errors, and the mismatch is
> invisible unless you happen to look at the picture.

---

## 3. H2 — cost of aligning a population with a pooled reward model

Two quantities, both evaluated under the true population objective at matched
KL:

- `d_het` — true optimum minus the **exact** optimum of the pooled objective.
  Isolates heterogeneity: when the population is homogeneous the pooled
  objective *is* the true one, so this must be 0. It is (`−0.0000` at ρ=1 in
  every configuration) — that is the control.
- `d_tot` — true optimum minus the recipe as practised (exp-tilt on the pooled
  model). `d_tot − d_het` is the Φ-family gap, present without heterogeneity.

| N | ρ | scale | `d_het` | `d_tot` |
|---|---|---|---|---|
| 1 | 1.0 | 0.0 | −0.0000 | −0.0000 |
| 1 | 0.4 | 0.8 | 0.0509 | 0.0509 |
| 4 | 1.0 | — | −0.0000 | 0.0538 |
| 4 | 0.7 | 0.0 | 0.0135 | 0.0678 |
| 4 | 0.4 | 0.8 | **0.0540** | 0.0953 |
| 16 | 1.0 | — | −0.0000 | 0.1016 |
| 16 | 0.7 | 0.8 | 0.0208 | 0.0859 |
| 16 | 0.4 | 0.8 | 0.0405 | 0.0803 |

Two readings, both worth keeping:

1. **Scale dispersion matters more than disagreement.** With `scale_spread=0`
   the gap stays ≤ 0.02 even at ρ=0.1; with `scale_spread=0.8` it reaches
   0.054. Consistent with §1 — reward-scale heterogeneity is precisely what
   separates `r̄` from `C_avg`. Ordering disagreement alone is comparatively
   benign.
2. **The gap is not monotone in disagreement**, peaking near ρ=0.4 rather than
   ρ=0.1. Plausibly because under near-total disagreement no policy can help
   anyone much, so achievable win rates compress toward 0.5 and absolute gaps
   shrink. Worth confirming rather than asserting.

Headline: the *alignment-time* cost of pooling is real but **modest** (≤ 0.054).
The interesting cost is elsewhere — see H3.

---

## 4. H3 — inference-time compute is a majoritarian force

**No training at all.** Take `π_ref`, apply Best-of-N with the deployed
selector, and ask how each type fares. Statistic: win rate of `π_ref^BoN`
against plain `π_ref` under that type's own reward. `0.5` = neutral.
Two types, minority 20% of the population, rewards anticorrelated (`anti=0.8`),
60 seeds.

| selector | N=1 | N=4 | N=16 | N=64 | | utilitarian @ N=64 |
|---|---|---|---|---|---|---|
| **mean** (pooled RM) | 0.500 | 0.313 | 0.232 | **0.222** | | 0.797 |
| **calibrated** | 0.500 | 0.310 | 0.246 | 0.257 | | 0.805 |
| **nash** | 0.500 | 0.392 | 0.416 | 0.438 | | 0.778 |
| **maxmin** | 0.500 | 0.567 | 0.627 | **0.647** | | 0.642 |

*(minority win rate; last column is the population average)*

- Deploying BoN on a pooled reward model drives the minority from 0.500 to
  **0.222** — its own reward is worse under the BoN output than under plain
  sampling, roughly 78% of the time — and the harm **increases monotonically
  with N**. More inference compute, more majoritarian.
- The **scale-free calibrated aggregate does not help** (0.257). It is still
  majority-weighted; removing cardinal scale is orthogonal to protecting a
  minority. This corrects a guess I had made earlier that it would.
- **Nash welfare is the good tradeoff**: minority 0.222 → 0.438 (+22 points)
  for 1.9 points of utilitarian welfare.
- **Max-min fully protects** the minority (0.647) but costs 15 points of
  utilitarian welfare.

Requires **anticorrelation**, not mere difference (`N=32`, selector = mean,
120 seeds):

| minority weight | anti=0.0 | anti=0.4 | anti=0.8 |
|---|---|---|---|
| 0.10 | 0.590 | 0.408 | **0.189** |
| 0.20 | 0.636 | 0.455 | 0.210 |
| 0.35 | 0.728 | 0.569 | 0.324 |
| 0.50 | 0.794 | 0.720 | 0.611 |

At `anti=0` every type *gains* (BoN puts positive weight on the minority's
reward through `r̄`). Harm requires the minority to want something the majority
actively disprefers, and scales with how small the minority is.

> An earlier 12-seed run put the `anti=0` cell at 0.463, below neutral, which
> contradicts the mechanism. It was noise — 120 seeds gives 0.590 ± 0.023, and
> a 300k-sample Monte Carlo confirmed the analytic selection map to 4e-4.
> Underpowered cells in a monotone sweep are easy to over-read.

---

## 4a. H4 — the social-choice rule moves with the deployment knob

This is what §1a's correction turns into, and it is the strongest result here.

Because InfAlign's objective is a **win rate**, its heterogeneous optimum *is*
NBC. That is structural, not incidental: **inference-aware alignment targets
Borda count by construction**, and therefore inherits every pathology in §4.3.

The new part is *which* `D`. NBC is defined against an alternatives
distribution; under an inference-time procedure the operative one is
`π_ref^T`, not `π_ref`. So the induced aggregation rule is

```
c_N(y) = Σ_u w_u C_{r_u, π_ref^BoN(N)}(y) = NBC_{π_ref^BoN(N)}(y)
```

and `N` — a latency/cost knob — moves `D`. Their §4.3 sensitivity is a
*data-collection* choice a careful practitioner controls. This one is a
**deployment** parameter, tuned by people optimizing for cost.

**H4a — their own mediocrity example, with BoN.** At `N=1` we reproduce the
paper exactly: `NBC = (0.444, 0.611, 0.444)` for (short, med, long), so DPO/IPO
pick the mediocre option while `π*` ranks short = long above med. Raising `N`
does **not** repair this — it entrenches it, `NBC(med) → 0.667` against
`0.500`. (Short and long are exactly tied throughout; the apparent reordering
between them at `N=4` is a floating-point artifact and means nothing.)

**H4b — how often does `N` alone change the winner?** 400 random 3-type
populations, comparing the NBC winner at `N=1` against larger `N`:

| N | winner flipped vs N=1 | agrees with `π*` | rank corr vs N=1 |
|---|---|---|---|
| 1 | 0.0% | 68.2% | 1.000 |
| 8 | 22.2% | 67.0% | 0.868 |
| 32 | 25.5% | 63.7% | 0.823 |
| 64 | **26.2%** | **63.2%** | 0.811 |

Changing only the inference budget flips the winner in **a quarter** of
populations, and agreement with the paper's target `π*` *degrades* with `N`.
For scale: the paper's own perturbation experiment found NBC rankings change in
20% of 19 Pew surveys under TV shifts in `D`. Turning up `N` is comparably
disruptive.

Scoping (flip rate at `N=32`, 400 seeds each):

| ρ | scale 0.0 | scale 0.8 | `π*` agreement (N=1 → N=32) |
|---|---|---|---|
| 1.0 | **0.0%** | **0.0%** | 100% → 100% |
| 0.7 | 14.8% | 14.8% | 84.8% → 80.2% |
| 0.4 | 24.0% | 23.8% | 79.5% → 72.5% |
| 0.2 | 29.2% | 25.5% | 75.5% → 66.5% |

Clean control: **zero drift and perfect `π*` agreement at ρ=1**, so the effect
is caused by heterogeneity, not by BoN. And note the contrast with H2 — the
drift is driven by *ordering disagreement* and is essentially **independent of
scale dispersion** (14.8% vs 14.8%), whereas the H2 alignment-time gap was
driven mainly by scale. Two different mechanisms; worth keeping distinct.

---

## 4b. H5 — the deployment knob, measured in their units

Their perturbation experiment moves the alternatives distribution `D` by a TV
distance and reports how often NBC's ranking changes: across 19 Pew surveys,
20% of cases change, and among those the median TV needed is **< 0.23**.

Setup here mirrors their real-data example — 5 options (the Pew A–E scale),
3 types at the Pew weights (.45/.48/.07), uniform `D` and `π_ref` as §4.3
assumes, 600 populations.

**Q1 — how far does `N` move `D`?**

| N | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| median TV from `π_ref` | **0.240** | 0.470 | 0.632 | 0.772 | 0.799 | 0.800 |
| NBC winner flipped | 3.5% | 9.3% | 16.7% | 21.0% | 21.0% | 21.0% |

**The single smallest possible increase in inference budget — `N=1→2` — already
moves `D` by 0.240, past the 0.23 that flips half their Pew cases.** By `N=8`
it is 0.63, and it saturates near 0.80. A *data-collection* shift of that size
would be indefensible and obvious; the same shift arrives free with a latency
decision.

Validation of the synthetic setup: the smallest **random** TV shift that flips
the winner has median **0.251** here (25th pct 0.111), against their 0.23 on
real survey data. Close enough to take the construction seriously. Note 141/600
populations were flippable at all — the median is conditional on flippability,
as theirs is.

**Q2 — size or direction?** (H5b, TV-matched arms by construction: BoN driven
by a random *permutation* of the selector ranking, and by `−r̄`, both give
identical TV values to BoN on `r̄`.) Flip rate at TV > 0.5, n = 7500 per arm:

| arm | flip rate |
|---|---|
| **BoN on `r̄`** | **19.2%** (se 0.5%) |
| permuted selector | 13.5% (se 0.4%) |
| anti-BoN (`−r̄`) | 14.3% (se 0.4%) |

**Both matter.** Size does most of the work, but direction adds a real ~40%
relative excess — `r̄`-aligned shifts are more disruptive than TV-matched
shifts in an arbitrary direction, at roughly 9 standard errors.

The excess is specific to selecting the *top*: anti-BoN (13.5% → 14.3%) is
barely above the permuted arm, so it is not the reward *axis* that matters.
Plausible mechanism — concentrating the alternatives pool on the best responses
makes every comparison "how do you fare against the best?", a far more
discriminating test that re-sorts the middle of the field, whereas
concentrating on the worst compresses everyone's win rate upward.

> H5's first pass compared against random Dirichlet perturbations and read
> "no difference per unit TV". That arm had n = 44 above TV 0.5 — where BoN
> actually lives. The TV-matched controls with 170× the samples reverse the
> conclusion. Underpowered control arms have now produced a wrong reading twice
> in this project.

---

## 5. Where this leaves the line

Solid:

- the `C_avg` proposition and the `C_avg` ≠ `C_bar` separation (proved + verified);
- Thm. 2 transferability degrading under heterogeneity (median 0 → 0.0155);
- the majoritarian effect and its Nash/max-min remedies (large, clean, monotone).

Closed (negatively): the "target `C_avg` to escape the degeneracy" idea. See
§1a — it is NBC, it is what DPO already does, it is what §4.3 argues against,
and Theorem 6.2 is in a different regime anyway. Do not revisit.

Open, in rough order of value:

1. **Run H5 on their actual Pew data.** The synthetic replication lands at
   median flip-TV 0.251 against their 0.23, so the construction is sound — but
   the argument is far stronger stated on the same 19 surveys they use. Their
   code and data are public: `https://github.com/arashtne/dahp`. This is the
   single highest-value remaining task and it is mostly plumbing.
2. **Does the drift have a direction, or is it just noise?** H4 measures
   *change*, and agreement with `π*` degrades — but is BoN systematically
   biased toward some class of options (extreme? majority-favoured?), or does
   it merely perturb? H3's majoritarian result suggests direction; connecting
   the two would turn "the rule moves" into "the rule moves *toward the
   majority*", which is far stronger.
3. **Does `R* = NBC` survive `T ≠ identity`?** Under BoN, `R*` is the Thm.-1
   fixed point involving `C_{r_u,π*}` — evaluated at the optimum, not `π_ref`,
   so not directly observable from off-policy data. Whether the identification
   problem returns here is unresolved.
4. **Fair inference-aware alignment.** H3 only varies the selector at
   `π = π_ref`; the full version trains `π` *and* chooses the selector jointly.
   Note their §6 "Averaging Personalized Rewards" — per-type reward models,
   averaged, then relabel — is consistent *and* sample-efficient. That is the
   natural baseline for any fair-selector proposal, and it sidesteps NBC
   entirely.

## Reproducing

```bash
.venv/Scripts/python.exe heterogeneous/test_het.py         # verification
.venv/Scripts/python.exe heterogeneous/h1_transfer.py      # H1 transfer test
.venv/Scripts/python.exe heterogeneous/run_het.py          # H2, H3 (+ superseded H1)
.venv/Scripts/python.exe heterogeneous/h4_borda_drift.py   # H4 Borda drift
.venv/Scripts/python.exe heterogeneous/h5_tv_shift.py      # H5 TV shift, raw
.venv/Scripts/python.exe heterogeneous/h5b_control.py      # H5b size vs direction
.venv/Scripts/python.exe heterogeneous/h6_exact_tv.py      # H6 their exact LP
.venv/Scripts/python.exe heterogeneous/h5_replot.py        # final H5 figure (run last)
```

`h5_replot.py` builds the H5 figure from `summary.json`, so it must run **after**
`h5_tv_shift.py` and `h5b_control.py`. Script → figure, one output each:

| script | figure |
|---|---|
| `h1_transfer.py` | `h1_transfer.png` — **the H1 figure used in the report** |
| `run_het.py` | `h1_spread_SUPERSEDED.png`, `h2_recipe_gap.png`, `h3_majoritarian.png` |
| `h4_borda_drift.py` | `h4_borda_drift.png` |
| `h5_tv_shift.py` | `h5_tv_raw_SUPERSEDED.png` |
| `h5_replot.py` | `h5_tv_shift.png` — **the H5 figure used in the report** |

Anything ending `_SUPERSEDED` is kept only for the record; see §2 for H1 and the
`h5_replot.py` docstring for H5. Both were previously colliding with the live
figure of the same experiment — verified clean, no two scripts now share an
output path.

Caveats: single prompt, `n ≤ 14`, `U ≤ 5`, synthetic rewards, exact discrete
BoN. `HetInstance` subclasses the homogeneous `core.Instance` and overrides the
objective coefficient `c`, so all gradient machinery and its finite-difference
and Monte-Carlo validation carry over unchanged.
