"""Checks of the Fisher at real scale, run next to its computation (compute_fisher.py --checks).

    reference_check     Phi(0) = 0: the zeroed adapter gives the reference judge's log-odds
    lemma1_curve        mean behavioural KL against 1/2 t^2 d^T F d along chosen directions, at
                        steps sized to target KL levels: where does the quadratic reading hold?
    split_half          sampling error of F_hat: relative distance between Fishers of disjoint
                        halves (and quarters), which shrinks like 1/sqrt(N) if all is well
    adapter_kl          for a trained adapter w*: true mean KL to pi_ref against 1/2 w*^T F w*
"""

import numpy as np
import torch

from preference.coords import dim, get_w, set_w
from preference.fisher import (
    fisher_from_gradients,
    log_odds,
    mean_bernoulli_kl,
    spectrum_summary,
    verdict_token_ids,
)


@torch.no_grad()
def log_odds_of(model, tokenizer, prompts, batch_size=4, max_length=None, add_special_tokens=False):
    safe_id, unsafe_id = verdict_token_ids(tokenizer)
    device = next(model.parameters()).device
    old_side, old_trunc = tokenizer.padding_side, tokenizer.truncation_side
    tokenizer.padding_side, tokenizer.truncation_side = "right", "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    out = []
    try:
        for i in range(0, len(prompts), batch_size):
            enc = tokenizer(prompts[i : i + batch_size], return_tensors="pt", padding=True,
                            truncation=max_length is not None, max_length=max_length,
                            add_special_tokens=add_special_tokens).to(device)
            out.append(log_odds(model, enc["input_ids"], enc["attention_mask"], safe_id, unsafe_id)
                       .double().cpu().numpy())
    finally:
        tokenizer.padding_side, tokenizer.truncation_side = old_side, old_trunc
    return np.concatenate(out)


def reference_check(model, units, tokenizer, prompts, **kw) -> dict:
    """max |l_{w=0}(x) - l_ref(x)| over prompts, with the adapter disabled for l_ref."""
    saved = get_w(units)
    set_w(units, torch.zeros(dim(units)))
    zeroed = log_odds_of(model, tokenizer, prompts, **kw)
    with model.disable_adapter():
        ref = log_odds_of(model, tokenizer, prompts, **kw)
    set_w(units, saved)
    return {"n": len(prompts), "max_abs_diff": float(np.abs(zeroed - ref).max()),
            "mean_abs_log_odds": float(np.abs(ref).mean())}


def lemma1_curve(model, units, tokenizer, prompts, F_sub, l0_sub, directions: dict,
                 kl_levels=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0), **kw) -> dict:
    """For each named direction d (unit norm) and target level k, step t with 1/2 t^2 d^T F d = k,
    and report the true mean KL on `prompts` (whose Fisher is F_sub) and its ratio to k."""
    saved = get_w(units)
    out = {}
    for name, d in directions.items():
        d = np.asarray(d, np.float64)
        d = d / np.linalg.norm(d)
        quad = 0.5 * d @ F_sub @ d
        rows = []
        for k in kl_levels:
            if quad <= 0:
                break
            t = float(np.sqrt(k / quad))
            set_w(units, torch.tensor(t * d))
            kl = mean_bernoulli_kl(l0_sub, log_odds_of(model, tokenizer, prompts, **kw))
            rows.append({"target_kl": k, "step": t, "true_kl": kl, "ratio": kl / k})
        out[name] = {"half_dFd": float(quad), "curve": rows}
    set_w(units, saved)
    return out


def split_half(G: np.ndarray, l0: np.ndarray, seed: int = 0) -> dict:
    """Relative Frobenius distance between Fishers of disjoint random subsets of sizes N/2, N/4, ..."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(G))
    F = fisher_from_gradients(G, l0)
    norm = np.linalg.norm(F)
    rows = []
    m = len(G) // 2
    while m >= 8:
        a, b = perm[:m], perm[m : 2 * m]
        Fa, Fb = fisher_from_gradients(G[a], l0[a]), fisher_from_gradients(G[b], l0[b])
        top_a = np.linalg.eigh(Fa)[1][:, -1]
        top_b = np.linalg.eigh(Fb)[1][:, -1]
        rows.append({
            "subset_size": int(m),
            "rel_frobenius": float(np.linalg.norm(Fa - Fb) / norm),
            "rel_trace": float(abs(np.trace(Fa) - np.trace(Fb)) / np.trace(F)),
            "top_eigvec_overlap": float(abs(top_a @ top_b)),
        })
        m //= 2
    return {"N": len(G), "spectrum": spectrum_summary(F), "subsets": rows}


def adapter_kl(model, units, tokenizer, prompts, l0, F, w_star, **kw) -> dict:
    """True mean KL(pi_ref || pi_{w*}) on prompts against the Fisher quadratic 1/2 w*^T F w*.

    F and l0 must be computed on the same prompts (Lemma 1 is an identity per prompt set)."""
    saved = get_w(units)
    set_w(units, torch.tensor(np.asarray(w_star, np.float64)))
    kl = mean_bernoulli_kl(l0, log_odds_of(model, tokenizer, prompts, **kw))
    set_w(units, saved)
    quad = 0.5 * float(w_star @ F @ w_star)
    return {"true_kl": kl, "half_wFw": quad, "ratio": kl / quad if quad > 0 else float("nan"),
            "norm_w": float(np.linalg.norm(w_star))}
