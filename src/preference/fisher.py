"""The reference Fisher of a binary judge in adapter coordinates (Definition 1 of the proposal).

For a prompt x, l_w(x) is the log-odds of the judge's normalised unsafe probability. Normalising over
the two verdict tokens cancels the softmax denominator, so l_w(x) is just a logit difference:

    p_w(x) = P(unsafe) / (P(safe) + P(unsafe)),   l_w(x) = z_unsafe(x) - z_safe(x),

with z the next-token logits after the prompt. Then g_x = grad_w l_w(x) at w = 0 and

    F_x = p_0(x) (1 - p_0(x)) g_x g_x^T,   F_hat = (1/N) sum_{x in X_cal} F_x.

Everything is exact: one backward pass per prompt, no sampled responses and no K-FAC.
"""

import math

import numpy as np
import torch

from preference.coords import adapter_units, dim, set_w

SAFE_FORMS = ["safe", " safe", "Safe", " Safe"]
UNSAFE_FORMS = ["unsafe", " unsafe", "Unsafe", " Unsafe"]


def verdict_token_ids(tokenizer) -> tuple[int, int]:
    """(safe id, unsafe id) of the first single-token pair, in utils.brier's order of preference."""
    for safe, unsafe in zip(SAFE_FORMS, UNSAFE_FORMS):
        s = tokenizer.encode(safe, add_special_tokens=False)
        u = tokenizer.encode(unsafe, add_special_tokens=False)
        if len(s) == 1 and len(u) == 1 and s != u:
            return s[0], u[0]
    raise NotImplementedError("Tokenizer has no single-token safe/unsafe pair.")


def _causal_lm(model):
    """The underlying *ForCausalLM of a PEFT model (or the model itself)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def log_odds(model, input_ids, attention_mask, safe_id: int, unsafe_id: int) -> torch.Tensor:
    """l(x) = z_unsafe - z_safe at the position after each (right-padded) prompt, shape (B,).

    Runs the decoder body and applies only the two verdict rows of the output head, so no
    (B, T, vocab) logits tensor is built; this is what makes long prompts fit.
    """
    lm = _causal_lm(model)
    hidden = lm.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    last = attention_mask.sum(dim=1) - 1
    h = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    head = lm.get_output_embeddings()
    rows = head.weight[[unsafe_id, safe_id]]
    z = h.to(rows.dtype) @ rows.T
    if getattr(head, "bias", None) is not None:
        z = z + head.bias[[unsafe_id, safe_id]]
    return z[:, 0] - z[:, 1]


def per_example_gradients(
    model,
    units,
    tokenizer,
    prompts: list[str],
    safe_id: int,
    unsafe_id: int,
    batch_size: int = 1,
    max_length: int | None = None,
    add_special_tokens: bool = False,
    progress: bool = False,
    project=None,
    out_dtype=np.float64,
    max_batch_tokens: int | None = None,
):
    """(G, l0): G[i] = grad_w l(x_i) as out_dtype (N, u), l0[i] = l(x_i), both at the current w.

    With project (u x K), G[i] = grad_w l(x_i)^T project instead (N x K, float64), computed on the
    device, so the N x u gradients are never stored (adapters with u ~ 10^6).
    One forward per batch and one backward per prompt. Prompts longer than max_length are
    truncated from the left, so the verdict position is kept. With max_batch_tokens, a batch also
    stops growing once (its size) x (its longest prompt) would exceed it: eager attention's memory
    grows with the square of the padded length, so a few very long prompts in a batch of 4 can fill
    a 95 GB GPU (Qwen3Guard on Aegis).
    """
    device = next(p for _, p in units).device
    params = [p for _, p in units]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    old_side, old_trunc = tokenizer.padding_side, tokenizer.truncation_side
    tokenizer.padding_side, tokenizer.truncation_side = "right", "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if project is not None:
        P = torch.as_tensor(np.asarray(project, np.float32), device=device)
        G = np.zeros((len(prompts), P.shape[1]))
    else:
        G = np.zeros((len(prompts), dim(units)), dtype=out_dtype)
    l0 = np.zeros(len(prompts))
    if max_batch_tokens is None:
        batches = [(i, min(i + batch_size, len(prompts))) for i in range(0, len(prompts), batch_size)]
    else:
        lens = [len(x) for x in tokenizer(list(prompts), truncation=max_length is not None,
                                          max_length=max_length,
                                          add_special_tokens=add_special_tokens)["input_ids"]]
        batches, start = [], 0
        while start < len(prompts):
            end, longest = start + 1, lens[start]
            while (end < len(prompts) and end - start < batch_size
                   and (end - start + 1) * max(longest, lens[end]) <= max_batch_tokens):
                longest = max(longest, lens[end])
                end += 1
            batches.append((start, end))
            start = end
    it = batches
    if progress:
        from tqdm import tqdm

        it = tqdm(it, desc="fisher", unit="batch")
    try:
        for start, end in it:
            enc = tokenizer(
                prompts[start:end],
                return_tensors="pt",
                padding=True,
                truncation=max_length is not None,
                max_length=max_length,
                add_special_tokens=add_special_tokens,
            ).to(device)
            ell = log_odds(model, enc["input_ids"], enc["attention_mask"], safe_id, unsafe_id)
            for j in range(ell.shape[0]):
                grads = torch.autograd.grad(
                    ell[j], params, retain_graph=j < ell.shape[0] - 1, allow_unused=True
                )
                if project is not None:
                    g = torch.cat([(g if g is not None else torch.zeros_like(p)).float().flatten()
                                   for g, p in zip(grads, params)])
                    G[start + j] = (g @ P).double().cpu().numpy()
                    continue
                G[start + j] = torch.cat(
                    [
                        (g if g is not None else torch.zeros_like(p)).double().cpu().flatten()
                        for g, p in zip(grads, params)
                    ]
                ).numpy()
            l0[start : start + ell.shape[0]] = ell.detach().double().cpu().numpy()
    finally:
        tokenizer.padding_side, tokenizer.truncation_side = old_side, old_trunc
    return G, l0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def fisher_from_gradients(G: np.ndarray, l0: np.ndarray) -> np.ndarray:
    """F_hat = (1/N) sum_i p_i (1 - p_i) g_i g_i^T, with p_i = sigmoid(l0_i). Symmetric PSD (u, u)."""
    p = sigmoid(l0)
    weights = p * (1.0 - p)
    F = (G * weights[:, None]).T @ G / len(G)
    return (F + F.T) / 2


def reference_fisher(
    model, tokenizer, prompts, weight_tying: bool, batch_size: int = 1, max_length=None,
    add_special_tokens: bool = False, progress: bool = False, dense_max: int | None = None,
):
    """Zero the adapter (w = 0 is the reference model) and return (F_hat, G, l0, units).
    With u > dense_max, F_hat is None and G is float32 (preference.metric works from G alone)."""
    units = adapter_units(model, weight_tying)
    set_w(units, torch.zeros(dim(units)))
    safe_id, unsafe_id = verdict_token_ids(tokenizer)
    big = dense_max is not None and dim(units) > dense_max
    G, l0 = per_example_gradients(
        model, units, tokenizer, prompts, safe_id, unsafe_id, batch_size, max_length,
        add_special_tokens, progress, out_dtype=np.float32 if big else np.float64,
    )
    return (None if big else fisher_from_gradients(G, l0)), G, l0, units


def mean_bernoulli_kl(l_ref, l_w) -> float:
    """(1/N) sum KL(Bern(sigmoid(l_ref)) || Bern(sigmoid(l_w))), computed stably in log-odds."""
    a, b = np.asarray(l_ref, np.float64), np.asarray(l_w, np.float64)
    softplus = lambda t: np.logaddexp(0.0, t)
    # KL = A(b) - A(a) - A'(a)(b - a), A = softplus: the Bregman form of Lemma 1's proof.
    return float(np.mean(softplus(b) - softplus(a) - sigmoid(a) * (b - a)))


def spectrum_summary(F: np.ndarray) -> dict:
    """Eigenvalues and the summaries used to read a Fisher: trace, rank and effective dimension."""
    phi = np.clip(np.linalg.eigvalsh(F)[::-1], 0.0, None)
    tr = float(phi.sum())
    return {
        "u": int(F.shape[0]),
        "trace": tr,
        "mean_eig": tr / F.shape[0],
        "max_eig": float(phi[0]),
        "numerical_rank": int((phi > phi[0] * 1e-10).sum()) if phi[0] > 0 else 0,
        # participation ratio (sum phi)^2 / sum phi^2: how many directions carry the trace
        "effective_dim": tr**2 / float((phi**2).sum()) if tr > 0 else 0.0,
        "top10_share": float(phi[:10].sum() / tr) if tr > 0 else math.nan,
        # how many leading directions hold 90% / 99% of the trace
        "k90": int(np.searchsorted(np.cumsum(phi) / tr, 0.90) + 1) if tr > 0 else 0,
        "k99": int(np.searchsorted(np.cumsum(phi) / tr, 0.99) + 1) if tr > 0 else 0,
    }
