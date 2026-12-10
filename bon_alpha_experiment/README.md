# One-parameter BoN selector experiment

Does optimising the curvature of a shared scalar transformation improve
population welfare under Best-of-N selection?

Everything is exact. BoN output distributions are computed in closed form with
tie-aware group masses, so there is no rollout noise: the only randomness is
the draw of an instance. No language model, API, GPU or policy training.

## Objective and comparator

Primary objective, maximised over a single scalar `alpha >= 0`:

    Delta J(alpha; N) = sum_u w_u log(2 * v_u(q))

where `v_u(q) = sum_y q_y C[y,u]` and `C` is the deterministic half-tie-credit
calibrated reward. The comparator is always the **unprocessed** reference `p`,
never the BoN-processed reference. Reference sampling has `Delta J = 0`.

Selector family, scored with the stable log-power-mean form:

    s_alpha(y) = sum_u w_u phi_alpha(C[y,u]),
    phi_alpha(t) = (t^(1-alpha) - 1)/(1-alpha),  phi_1(t) = log t

`alpha=0` reproduces the pop ordering `C @ w`; `alpha=1` the response-level Nash
score `log(C) @ w`. Large alpha approaches a max-min ordering but is not the
same object as the separate `max_min` baseline.

## Running

```bash
.venv/Scripts/python.exe bon_alpha_experiment/checks.py            # do this first
.venv/Scripts/python.exe bon_alpha_experiment/run_experiment.py --stage pilot
.venv/Scripts/python.exe bon_alpha_experiment/run_experiment.py --stage primary
.venv/Scripts/python.exe bon_alpha_experiment/run_experiment.py --stage largen
.venv/Scripts/python.exe bon_alpha_experiment/run_experiment.py --stage sensitivity
.venv/Scripts/python.exe bon_alpha_experiment/run_experiment.py --stage shared
.venv/Scripts/python.exe bon_alpha_experiment/make_figures.py
```

`--stage all` runs every stage. Smoke test with `--stage pilot --n-pilot 5`
(about 3 seconds). Instance counts are overridable with `--n-primary`,
`--n-sens`, `--n-largen`, `--n-tune`, `--n-test`.

`checks.py` runs the eighteen Section 10 checks, including brute-force
enumeration of every sample-index sequence for `n=3, N=2,3,4` against the group
formula, and a tie-tolerance sweep at `1e-14 / 1e-12 / 1e-10`.

## Conditions

`condition_ids.json` is written at run time. IDs 0-1 are the two main
generators at `n=14`; 2-13 the generator-A conflict grid; 14-17 the
generator-B robustness conditions; **18-25 are large response sets**
(`n = 32, 64, 128, 256` for both generators), which are an addition to the
original specification rather than part of it.

## Reproducibility

Instances come from `SeedSequence([20260930, stage_id, condition_id,
instance_id])`; the bootstrap uses master seed 20260931. Generation is
therefore deterministic, and `data/instances.npz` additionally stores every
`R`, `w`, `p` actually used in the primary and large-n stages.

## What the search does and does not certify

`alpha_oracle` is an optimum over the *evaluated* candidate set for that
instance and budget, not a certified optimum over the continuous half-line and
not an optimum over all selectors. The search evaluates the bounded initial
grid, two rounds of plateau refinement, a boundary audit at `alpha = 48, 64`
when a best plateau reaches `alpha_max`, and a bracketed ordering-crossing
audit inside the final refinement intervals. Runs made with
`--no-ordering-audit` are grid-only and are labelled as such in
`results/diagnostics.json`.

Alpha is often weakly identified: hard BoN is piecewise constant in alpha, so
many values induce the same ranking and the same welfare. `selected_alphas.csv`
reports the equivalent-best range, not only a point.

## Files

| file | contents |
|---|---|
| `bon_core.py` | calibration, stable alpha scores, exact tie-aware BoN, metrics, generators, grids |
| `checks.py` | Section 10 mathematical checks |
| `run_experiment.py` | stages, alpha search, bootstrap, paired differences |
| `make_figures.py` | figures 1-8 plus the large-n addition |
| `results/` | per-instance metrics, selected alphas, summaries, paired differences, diagnostics |
| `data/` | saved instances |

Nash welfare can improve while a type stays below 0.5. That is not a no-harm
guarantee, and win-rate parity is not equality of expected cardinal rewards.
