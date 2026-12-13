"""Tiny random Llama judges, built through Lamb et al.'s own build_adapter, for CPU tests."""

import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

WORDS = [f"w{i}" for i in range(40)] + ["safe", "unsafe"]


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(["<pad>", "<bos>", "<eos>"] + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>"
    )


def tiny_llama(seed=0, layers=3):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=3 + len(WORDS), hidden_size=32, intermediate_size=48,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, initializer_range=0.2, tie_word_embeddings=False,
    )
    return LlamaForCausalLM(cfg).eval()


def build(adapter_type="tiny_lora", rank=4, u=2, weight_tying=True, seed=1, base_seed=0,
          dtype=torch.float32):
    """Lamb et al.'s build_adapter on a tiny base model (its loader patched to return it)."""
    import adapters.build as build_mod

    base = tiny_llama(base_seed)
    original = build_mod.load_base_model
    build_mod.load_base_model = lambda name, device_map=None: copy.deepcopy(base)
    try:
        model = build_mod.build_adapter(
            "tiny-llama", adapter_type, rank, rank, seed, u, weight_tying, device_map=None
        )
    finally:
        build_mod.load_base_model = original
    model = model.to(dtype).eval()
    if dtype == torch.float64:
        exact_float64_norms(model)
    return model


def exact_float64_norms(model):
    """Llama's RMSNorm upcasts to float32 even in a float64 model; compute it in float64 instead,
    so finite differences in tests are not drowned by float32 rounding."""
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(variance + self.variance_epsilon))

    for m in model.modules():
        if isinstance(m, LlamaRMSNorm):
            m.forward = forward.__get__(m)


def prompts(n, seed=0, min_len=3, max_len=12):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        length = int(torch.randint(min_len, max_len + 1, (1,), generator=g))
        idx = torch.randint(0, 40, (length,), generator=g).tolist()
        out.append("<bos> " + " ".join(f"w{i}" for i in idx))
    return out


@pytest.fixture
def tok():
    return tiny_tokenizer()
