# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## How to write your answers

This is a standing rule. It applies to everything in this directory, including explanations of
math and of experiment results. It matters here because the material is already hard; the writing
should not add to that.

**Answer first.** Open with the conclusion in one plain sentence. Put the reasoning after it.
Never build up to the answer.

**Short sentences. One idea each.** Break a long sentence into two short ones.

**Use common words.** Say "the method aims at the wrong target" before "the estimator is
inconsistent". Use a technical term only when it is genuinely needed, and gloss it in a few words
the first time it appears in a conversation: *inconsistent (more data does not fix it)*.
Do not use a formal phrase just because the papers use it.

**Be concrete.** Back every abstract claim with a small worked case: real numbers, a 4-bit label
pattern written out, a named file and line. If you cannot give an example, you probably do not
understand the claim well enough to state it yet.

**Do not over-format.** Plain prose and the occasional short bullet list. Avoid tables, nested
bullets, and header-heavy layouts unless the content is genuinely tabular.

What this rule does *not* change: be precise, and say plainly when a result is uncertain,
unverified, or wrong. Simple language is not the same as vague language.

## What this directory is

A research working directory: `papers/` (six PDFs) plus two synthetic-experiment codebases built on top of
them. There is no git repository and no packaging — the code is research scratch, run directly.

```bash
.venv/Scripts/python.exe experiments/test_core.py         # homogeneous: correctness checks
.venv/Scripts/python.exe experiments/run_experiments.py   # homogeneous: E0-E4
.venv/Scripts/python.exe heterogeneous/test_het.py        # heterogeneous: correctness checks
.venv/Scripts/python.exe heterogeneous/run_het.py         # heterogeneous: H2, H3
```

Dependencies (numpy, scipy, matplotlib) live in a project-local `.venv`. Always run the tests before
trusting a result — several findings in these notes were initially wrong for solver reasons, not
mathematical ones (see `NOTES.md` §9.1 and `heterogeneous/HET_NOTES.md` §2, §4).

**Two write-ups carry the actual findings and should be read before touching the code:**
`NOTES.md` (measurability condition for InfAlign-CTRL) and `heterogeneous/HET_NOTES.md`
(inference-aware alignment for a heterogeneous population).

`heterogeneous/het_core.py` subclasses `experiments/core.py`, so the homogeneous machinery — exact discrete
BoN/WoN with ties, analytic gradients — is shared and validated once.

### Two traps this codebase exists to avoid

Both were hit and fixed; both are easy to re-introduce.

1. **Vacuous restricted classes.** In a finite space with distinct rewards, `y ↦ C(y)` is injective, so
   `{Φ∘C}` is *every* reward and any "parametrization gap" is trivially zero. Restricted classes must be
   made non-vacuous deliberately (reward ties, or a recipe-prescribed `Φ` rather than the best one).
2. **Asymmetric search.** The objective is non-concave for WoN and for heterogeneous instances, so whichever
   policy class is given more restarts wins, which looks exactly like a real gap. `optimize.solve_pair`
   cross-seeds both classes; use it rather than solving them independently.

The research thread is **direct alignment under heterogeneous human preferences**, with a secondary
thread on **inference-aware alignment / Best-of-N**.

## Working with the material

Read the PDFs as text rather than paging through them visually — `pdftotext` is on PATH (`/mingw64/bin`):

```bash
pdftotext -f 1 -l 1 "papers/InfAlign.pdf" -   # first page only
pdftotext "papers/approx_alignment.pdf" -      # whole document
```

Filenames contain spaces; always quote paths.

## The intellectual structure

Two clusters, with `approx_alignment.pdf` as the live edge of the work.

**Cluster 1 — heterogeneous preferences (the core thread).**
`Direct Alignment with Heterogeneous Preferences.pdf` (Shirali et al., NeurIPS 2025, arXiv:2502.16320) is
the foundation paper. Its chain of results, which the other files build on:

- Users belong to distinct **user types**, each with its own reward function; the standard *preference
  homogeneity assumption* is false. Since user type is unobservable at serving time, the goal is a single
  universal policy, not per-type personalization.
- The only reward aggregation yielding a well-posed alignment problem is **affine**, so the target is
  KL-regularized maximization of the **average reward across user types** against a reference policy.
- **DPO does not maximize that objective** — it is inconsistent as soon as there is more than one user type.
- A consistent direct loss *is* constructible given full per-type feedback, but **no sample-efficient
  consistent direct loss exists**. This is the central tension: consistency vs. sample efficiency.

`IPO.pdf` (Azar et al.) supplies the theoretical vocabulary this sits in — the ΨPO family that contains
RLHF and DPO as special cases, and the two approximations (pairwise→pointwise rewards, reward-model
generalization) that direct methods try to shed.

**Cluster 2 — inference-aware alignment.** `BOND.pdf` (Best-of-N distillation via Jeffreys divergence),
`InfAlign.pdf` (calibrate-and-transform RL; the optimal policy under any inference-time decoder is standard
RLHF with a *transformed* reward), and `Inference-Aware Fine-Tuning.pdf` (imitation/RL methods for the
non-differentiable BoN argmax). Common premise: train-time and inference-time policies differ, and ignoring
that mismatch is suboptimal.

## The open questions (from `approx_alignment.pdf`)

`approx_alignment.pdf` — "Ali's Random Thoughts," dated June 14 2026 — is working notes, not a finished
paper. It restates the setup above and then poses what is actually being worked on. Treat these as the
project's agenda:

1. **What does "approximate" direct alignment even mean?** Escaping the impossibility result requires
   giving up consistency, but there is no accepted definition of a good approximation. The notes call this
   the most interesting open question.
2. **Is the impossibility Bradley-Terry–specific?** The problematic structure of the loss gradient comes
   from the BT assumption. Which property of a preference model governs the sample efficiency of a
   consistent direct loss?
3. **The filtering framing.** The notes reinterpret loss design as a filter over preference-label patterns
   `o ∈ {0,1}^U`. For |U| ≥ 4, the only nontrivial admissible filters put all weight on the two *unanimous*
   labels and zero everywhere else — so every data point where user types disagree contributes nothing to
   the gradient and is effectively discarded. The wanted object is a "spread-out" filter, but what makes a
   filter *good* is undefined. The notes flag this loss-design/sample-efficiency/filtering connection as
   possibly novel.

## Sibling directories

`../` holds parallel research threads that share machinery — notably `Off-Policy Admissibility of KL`
(KL regularization, Bregman divergences for regularized RL) and `Continual Alignment`. `../others/` is a
large general reference pool for alignment (reward model ensembles, over-optimization, inverse RL,
multi-objective alignment) and is the first place to look for background before searching externally.
