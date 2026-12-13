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
| `scripts/arc/` | Slurm jobs for Oxford ARC, steps 01 to 04 |
| `tests/` | 53 CPU tests on tiny random Llama judges built with Lamb's own `build_adapter` |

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

## Running on ARC

Clone under `$DATA`, `uv sync` on a login node, accept the Llama Guard licence and
`uv run huggingface-cli login`, check the ASSUMPTION lines in `scripts/arc/env.sh`, then from the
repo root:

```bash
sbatch scripts/arc/01_zero_shot.sh      # zero-shot risk, Aegis and BeaverTails
sbatch scripts/arc/02_lora_gt_aegis.sh  # Lamb's LoRA-GT, u = 1, 2, 4, bits 2, 3, 4 (array)
sbatch scripts/arc/03_fisher_aegis.sh   # Fisher per frame + checks (after 02 for the adapter KL check)
bash   scripts/arc/04_certify_aegis.sh  # CPU, seconds: the comparison table
```

Outputs land under `experiments/<dataset>/<model>/`: `baseline/`, Lamb's run directories (now with
`preference_results.json` per bit width), and `fisher/<frame>/fisher.npz` + `fisher_meta.json`.
