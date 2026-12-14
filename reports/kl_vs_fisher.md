# Fisher quadratic vs. true behavioural KL

*14 December 2026 · LoRA-GT adapters on Aegis 2.0, trained and evaluated on Isambard-AI*

**Result.** The Fisher quadratic ½ wᵀF̂w ranks trained adapters by their true behavioural divergence from the reference judge: Spearman 0.86 and log-scale Pearson 0.98 over 72 Llama Guard 3 1B adapters, against 0.72 and 0.79 over 54 Qwen3Guard-Gen-0.6B adapters. For Llama Guard, the preference term of the code, λ · ½ wᵀF̂w, is therefore a faithful measure of how far an adapter has moved from π_ref in behaviour.

![True KL against the Fisher quadratic](kl_vs_fisher.png)

## By model and adapter size

| Model | u per layer | Adapters | Spearman | Pearson (log) | Median KL / ½wᵀF̂w | Within ±25% | Ratio range | True KL range (nats) |
|---|---|---|---|---|---|---|---|---|
| Llama Guard 3 1B | 1 | 24 | 0.81 | 0.99 | 0.76 | 8 | 0.47–0.92 | 0.005–0.297 |
| Llama Guard 3 1B | 2 | 24 | 0.95 | 0.99 | 0.83 | 12 | 0.67–1.30 | 0.019–0.341 |
| Llama Guard 3 1B | 4 | 24 | 0.83 | 0.93 | 0.86 | 13 | 0.40–1.15 | 0.057–0.401 |
| **Llama Guard 3 1B** | **all** | **72** | **0.86** | **0.98** | | | | |
| Qwen3Guard-Gen 0.6B | 1 | 18 | 0.92 | 0.86 | 1.01 | 15 | 0.76–2.12 | 0.022–0.140 |
| Qwen3Guard-Gen 0.6B | 2 | 18 | 0.79 | 0.95 | 0.88 | 12 | 0.58–1.46 | 0.007–0.091 |
| Qwen3Guard-Gen 0.6B | 4 | 18 | 0.76 | 0.83 | 1.99 | 2 | 0.38–4.02 | 0.007–0.178 |
| **Qwen3Guard-Gen 0.6B** | **all** | **54** | **0.72** | **0.79** | | | | |

## Reading

- **Biased but rank-preserving for Llama Guard.** The quadratic overestimates the true KL by 15–25% (median ratio 0.76–0.86), consistently across adapters. It orders them correctly, which is what explaining differences between adapters needs.
- **It holds far from π_ref.** Llama Guard's adapters sit at 0.005–0.40 nats from the reference, further than Qwen's (0.007–0.18), as expected for a weaker base (zero-shot error 0.434 vs 0.292). Agreement survives at that distance.
- **Qwen at u = 4 is the exception.** The median adapter changes the verdicts twice as much as the quadratic predicts, and up to 4× more. The Fisher was estimated well there (split-half error 8%), so the miss is higher-order terms, not sampling noise.
- **Along single directions (Lemma 1),** the quadratic is within about 10–20% of the true KL up to a mean KL of 1e-2 in every Llama Guard frame, LoRA-XS r = 2 and r = 4 included.

## What this does not cover

- **LoRA-XS trained adapters.** The Fisher job's adapter check reads only LoRA-GT certificates. The divergence-path runs (`scripts/isambard/08_trajectory.sh`) log the true KL and ½ wᵀF̂w for every LoRA-XS checkpoint and will fill this gap.
- **Calibration prompts only.** Both quantities are averages over 64 unlabelled Aegis validation prompts. They measure divergence on the calibration distribution, not on S or the test split.

## Method

- **True KL:** mean over prompts of KL(Bern(p_ref(x)) ‖ Bern(p_w(x))), where p is the judge's probability of "unsafe" normalised over the two verdict tokens, computed from the two verdict logits in float32 (`preference/diagnostics.py: adapter_kl`).
- **Quadratic:** ½ wᵀF̂w with F̂ the exact reference Fisher of the same prompts (`preference/fisher.py`), and w = c q the deployed quantised adapter decoded from Lamb et al.'s certificate.
- **Data:** `results/isambard/experiments/Aegis-AI-Content-Safety-Dataset-2.0/<model>/fisher/tinylora_u*/fisher_meta.json`, field `checks.adapters`.

Reproduce the figure:

```bash
python scripts/plots/plot_kl_vs_fisher.py \
    results/isambard/experiments/Aegis-AI-Content-Safety-Dataset-2.0 reports/kl_vs_fisher.png
```
