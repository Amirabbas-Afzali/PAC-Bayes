"""Build and reload LoRA, LoRA-XS, TinyLoRA and VeRA adapters."""

import json
import os

import torch
from peft import LoraConfig, PeftModel, VeraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import set_seed

from adapters.lora_xs.initialization_utils import find_and_initialize
from adapters.tiny_lora import replace_latent_with_tinylora
from utils.models import is_nemotron_model, load_base_model

TARGET_MODULES = [
    "q_proj",
    "v_proj",
    "k_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
# PEFT does not save exclude_modules, so it is re-applied on every load.
NEMOTRON_EXCLUDE = r".*vision.*"
# [preference] trainable parameters of the adapters whose initial value is not pi_ref's own
# coordinates (LoRA: A0 random, B0 = 0; VeRA: lambda_d = d_initial, lambda_b = 0). Their adapter
# coordinates are measured from the initial value (preference.coords), recorded at build time.
ORIGIN_PARAMS = {"lora": ("lora_A", "lora_B"), "vera": ("vera_lambda_b", "vera_lambda_d")}
VERA_D_INITIAL = 0.1


def adapter_tag(adapter_type: str, rank: int, svd_rank: int = 4, weight_tying: bool = False) -> str:
    """Folder tag of an adapter frame (Fisher and run folders)."""
    if adapter_type == "tiny_lora":
        return f"tinylora_u{rank}_svdr{svd_rank}{'_tied' if weight_tying else ''}"
    return {"lora_xs": "loraxs", "lora": "lora", "vera": "vera"}[adapter_type] + f"_r{rank}"


def record_origin(model, adapter_type: str) -> None:
    """Store the initial value of every trainable adapter parameter on the model (float64, CPU), so
    that w = 0 is the freshly built adapter (= pi_ref, since B0 = 0 / lambda_b = 0)."""
    keys = ORIGIN_PARAMS.get(adapter_type)
    if keys is None:
        return
    model.pb_origin = {n: p.detach().double().cpu().clone()
                       for n, p in model.named_parameters() if any(k in n for k in keys)}


def lora_config(base_model: str, rank: int, alpha: int, target_modules=TARGET_MODULES):
    """LoRA on every attention and MLP projection (never Nemotron's vision tower)."""
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=target_modules,
        exclude_modules=NEMOTRON_EXCLUDE if is_nemotron_model(base_model) else None,
        bias="none",
        task_type="CAUSAL_LM",
    )


def build_adapter(
    base_model: str,
    adapter_type: str,
    rank: int,
    alpha: int,
    seed: int,
    u: int | None = None,
    weight_tying: bool = False,
    target_modules=TARGET_MODULES,
    device_map="auto",
):
    """Base model plus a fresh adapter; LoRA-XS and TinyLoRA get their seeded SVD frame (A, B, P)."""
    set_seed(seed)
    model = load_base_model(base_model, device_map=device_map)
    if adapter_type == "vera":
        # shared random projections from projection_prng_key (not saved: rebuilt from the seed)
        model = get_peft_model(model, VeraConfig(
            r=rank, target_modules=target_modules, projection_prng_key=seed,
            d_initial=VERA_D_INITIAL, save_projection=False, task_type="CAUSAL_LM"))
        model.to(torch.bfloat16)
        record_origin(model, adapter_type)
        return model
    peft_config = lora_config(base_model, rank, alpha, target_modules)
    model = get_peft_model(model, peft_config)
    if adapter_type != "lora":
        model.to(torch.float32)
        find_and_initialize(model, peft_config, rank=rank, n_iter=10, random_state=seed)
        if adapter_type == "tiny_lora":
            replace_latent_with_tinylora(model, rank, u, seed, weight_tying)
    model.to(torch.bfloat16)
    for p in model.parameters():
        p.data = p.data.contiguous()
    record_origin(model, adapter_type)
    return model


def load_loraxs(base_model: str, adapter_dir: str, seed: int, device_map=None):
    """Rebuild a LoRA-XS or TinyLoRA adapter from the seed and load its trained weights."""
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        cfg = json.load(f)
    model = build_adapter(
        base_model,
        cfg["adapter_type"],
        cfg["r"],
        cfg["lora_alpha"],
        seed,
        cfg.get("tiny_lora_u"),
        cfg.get("weight_tying", False),
        cfg["target_modules"],
        device_map or {"": "cuda"},
    )

    keys = set(model.state_dict())
    state = {}
    for k, v in load_file(
        os.path.join(adapter_dir, "adapter_model.safetensors")
    ).items():
        if "lora_A" in k or "lora_B" in k or k.endswith(".P"):
            continue
        # PEFT saves '.default_lora_latent_mapping' keys as '_lora_latent_mapping'.
        k = (
            k
            if k in keys
            else k.replace("_lora_latent_mapping", ".default_lora_latent_mapping")
        )
        if k not in keys:
            raise KeyError(f"Saved adapter key {k!r} not found in the rebuilt model")
        state[k] = v
    model.load_state_dict(state, strict=False)
    for n, p in model.named_parameters():
        p.requires_grad = n in state
    return model


def load_lora(base_model: str, adapter_dir: str, device_map=None):
    """Load a standard PEFT LoRA adapter."""
    model = load_base_model(base_model, device_map=device_map or {"": "cuda"})
    cfg = LoraConfig.from_pretrained(adapter_dir)
    if is_nemotron_model(base_model):
        cfg.exclude_modules = NEMOTRON_EXCLUDE
    model = PeftModel.from_pretrained(model, adapter_dir, config=cfg)
    for n, p in model.named_parameters():
        p.requires_grad = "lora_A" in n or "lora_B" in n
    return model


def load_adapter(base_model: str, adapter_dir: str, seed: int, device_map=None):
    """Load any adapter saved by this code, dispatching on its recorded adapter_type."""
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        adapter_type = json.load(f)["adapter_type"]
    if adapter_type == "lora":
        return load_lora(base_model, adapter_dir, device_map)
    return load_loraxs(base_model, adapter_dir, seed, device_map)
