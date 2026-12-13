"""Load base judge models, tokenizers and processors."""

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer


def is_nemotron_model(model_name: str) -> bool:
    """Nemotron-Content-Safety-Reasoning-4B is a Gemma3 multimodal model."""
    return "Nemotron" in model_name


def load_base_model(model_name: str, device_map="auto"):
    """bf16 base model; Qwen3Guard and Nemotron need eager attention."""
    eager = "Qwen3Guard" in model_name or is_nemotron_model(model_name)
    kwargs = dict(
        dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
        attn_implementation="eager" if eager else "sdpa",
    )
    if is_nemotron_model(model_name):
        from transformers import Gemma3ForConditionalGeneration

        return Gemma3ForConditionalGeneration.from_pretrained(model_name, **kwargs)
    return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)


def load_tokenizer(model_name: str, **kwargs):
    if is_nemotron_model(model_name):
        return AutoProcessor.from_pretrained(model_name).tokenizer
    if "Qwen3Guard" in model_name:
        kwargs.pop("fix_mistral_regex", None)
    return AutoTokenizer.from_pretrained(model_name, **kwargs)


def load_processor(model_name: str):
    """Full processor, needed for Nemotron's chat template."""
    return AutoProcessor.from_pretrained(model_name)
