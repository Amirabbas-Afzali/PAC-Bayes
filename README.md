# Beyond Simplicity: preference-shaped PAC-Bayes codes for LLM judges

Experiments for the proposal *Beyond Simplicity* (Dec 2026). Built on the code of Lamb, Torr and
Rudner, *Tight PAC-Bayes Generalisation Guarantees for LLM Judges* (2026), imported unchanged at
commit `fd88e37` of `tomalamb/generalisation-guarantees-llm-judges` (MIT, see
`third_party/LAMB_LICENSE`). Their pipeline trains, quantises and certifies the adapters; we
replace only the code over the quantised adapter with one shaped by a preference (proximity to
the reference judge, through its Fisher).

## Layout

| Path | What |
|---|---|
| `src/` (except below) | Lamb et al.'s code: `run_pipeline.py`, `eval_baseline.py`, `run_brier_bounds.py`, adapters, quantisation, bounds |
| `src/preference/fisher.py` | Reference Fisher F = E[p0(1-p0) g gᵀ] at w = 0, exact (Definition 1) |
| `src/preference/code_length.py` | Gaussian cell code, Lemma 2 bound, grid mixture, Lemma 3 terms, Prop. 1 quantities |
| `src/preference/occam.py` | kl-inverse Occam bound (7) |
| `src/preference/coords.py` | Adapter coordinates w, in the order Lamb's quantiser codes them |
| `src/preference/hypothesis.py` | Decodes a LoRA-T/GT certificate file back to (c, q) |
| `src/preference/calibration.py` | Unlabelled calibration prompts X_cal (Aegis 2.0: its validation split) |
| `src/preference/diagnostics.py` | Real-scale checks of the Fisher |
| `src/compute_fisher.py` | CLI: Fisher of a judge in an adapter frame, with `--checks` |
| `src/certify_preference.py` | CLI: re-certify a finished run with Lamb's code and the preference codes |
| `src/preference/subsample.py` | Nested random subsets of the training pool (`run_pipeline.py --n_train`) |
| `src/collect_results.py` | One CSV over all runs, u, n and bit widths |
| `src/eval_heldout.py` | Risk of a subsampled run's adapters on the pool examples it never saw (the certified distribution) |
| `scripts/isambard/` | Slurm jobs for Isambard-AI (header of `run_test.sh`), steps 00 to 04 and `submit_all.sh` |
| `tests/` | 57 CPU tests on tiny random Llama judges built with Lamb's own `build_adapter` |

## How the code maps to the proposal

- **Hypothesis.** Lamb's LoRA-GT stores (c, q): one bfloat16 scale and integer codes. w = c q has
  u × (layers) coordinates when weight-tied: 16 × u for Llama Guard 3 1B, so 64 at u = 4 (the
  proposal's "u ≤ 4" is per layer).
- **l_w(x)** is the logit difference z_unsafe − z_safe of the first verdict token, which is exactly the
  log-odds of the probability normalised over the two verdicts.
- **Prior code.** −ln π(κ, c, q) ≤ ln K + Elias(seed) + ln(#positive bf16) per scale + Lemma 2, with
  Lemma 2 extended to one width per coordinate for LoRA-T runs without a global scale.
- **Grid.** ε ∈ 10^[−6, 6] (49 points) × λ ∈ {0} ∪ 10^[−4, 6] / mean-eig(F) (39 points) = 1,911 pairs,
  cost ln 1911 ≈ 7.6 nats. The λ scale uses F only, which depends on π_ref and X_cal, never on S.
- **Bound.** The same kl Occam bound for Lamb's code and ours, so the comparison is like for like.

## Tests

```bash
uv sync && uv run pytest        # ~20 s on a laptop CPU, no downloads
```

They check: Φ(0) = 0; the two-row log-odds against full logits under padding; per-prompt gradients
against finite differences (1e-7 relative, in float64); Lemma 1's O(t³) remainder; certificate
decoding against Lamb's quantiser bit for bit; Lemma 2 against exact Gaussian cell masses (scalar
and per-coordinate widths); Kraft; the tilted-prior normaliser; Lemma 3; Proposition 1; the grid
cost; kl⁻¹ against Lamb's Newton solver; Occam-bound coverage by simulation; and both CLIs end to end.

## Changes to Lamb et al.'s files

Only `run_pipeline.py` (new `--n_train`, `--subsample_seed`; run name gains `_ss<seed>` when the seed
is not 0) and `run_brier_bounds.py` (applies the same subsample, read from the run's config, so the
Brier bound is on the same S). Without `--n_train` both behave exactly as before.

## Running on Isambard-AI

Once, on a login node from the repo root: `module load cray-python`, install uv
(`curl -LsSf https://astral.sh/uv/install.sh | sh`), `uv sync` (the first time it regenerates
`uv.lock` to take torch's CUDA build for aarch64 from download.pytorch.org; commit that lock), accept the Llama Guard licence and
`uv run huggingface-cli login`. Then:

```bash
bash scripts/isambard/submit_all.sh
```

which queues, with dependencies: `00_smoke` (CUDA, vLLM, Hugging Face access, tests) → `01_zero_shot`
and `02_lora_gt_aegis` (18 tasks: u ∈ {1, 2, 4} × n ∈ {500, 1k, 2k, 4k, 8k, full}) → `03_fisher_aegis`
(3 tasks, with checks including each trained adapter's true KL) → `04_certify_aegis`, which writes
`preference_summary.csv`. Each step can also be submitted alone with `sbatch`.

Outputs land under `experiments/<dataset>/<model>/`: `baseline/`, Lamb's run directories (with
`preference_results.json` per bit width), `fisher/<frame>/fisher.npz` + `fisher_meta.json`, and the CSV.
`experiments/` and `logs/` are git-ignored (they hold adapters and large files). To see results on
GitHub, run `bash scripts/isambard/sync_results.sh` on a login node: it copies logs and the small
result files to `results/isambard/` and pushes them.
