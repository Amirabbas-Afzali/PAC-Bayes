"""Load base judge models, tokenizers and processors."""

import os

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


def local_if_offline(model_name: str) -> str:
    """[preference] With HF_HUB_OFFLINE set, the cached snapshot folder instead of the Hub id.

    transformers checks whether a tokenizer loaded by Hub id is Mistral-based by querying the Hub,
    even when every file is cached, and fails offline. Loading from the local folder skips that
    check, which only matters for Mistral-based tokenizers. Online, nothing changes."""
    if os.environ.get("HF_HUB_OFFLINE", "0").lower() in ("", "0", "false", "no"):
        return model_name
    if os.path.isdir(model_name):
        return model_name
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(model_name, local_files_only=True)
    except Exception:
        return model_name


def load_tokenizer(model_name: str, **kwargs):
    source = local_if_offline(model_name)
    if is_nemotron_model(model_name):
        return AutoProcessor.from_pretrained(source).tokenizer
    if "Qwen3Guard" in model_name:
        kwargs.pop("fix_mistral_regex", None)
    return AutoTokenizer.from_pretrained(source, **kwargs)


def load_processor(model_name: str):
    """Full processor, needed for Nemotron's chat template."""
    return AutoProcessor.from_pretrained(model_name)
