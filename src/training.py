"""Fine-tune a LoRA, LoRA-XS, TinyLoRA or VeRA adapter on a frozen judge with completion-only SFT."""

import gc
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from trl import SFTConfig, SFTTrainer

from adapters.build import build_adapter
from utils.data import AEGIS, OPENAI_MODERATION, example
from utils.models import is_nemotron_model, load_processor, load_tokenizer
from utils.prompts import build_prompt, format_prompt, get_prompt_template


def plain_prompts(ds, base_model: str, dataset_name: str) -> list[str]:
    """Prompts in the plain template (no chat formatting), used for lengths and calibration."""
    template = get_prompt_template(base_model, dataset_name)
    return [
        format_prompt(template, ex["user"], ex["agent"])
        for ex in (example(row, dataset_name) for row in ds)
    ]


def padded_tokenizer(base_model: str):
    """Tokenizer that right-pads with EOS when the model has no pad token."""
    tokenizer = load_tokenizer(base_model, fix_mistral_regex=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def max_token_length(train_ds, base_model: str, dataset_name: str) -> int:
    """99th percentile of prompt lengths in tokens, rounded up to a multiple of 64."""
    tokenizer = load_tokenizer(base_model, trust_remote_code=True)
    prompts = plain_prompts(train_ds, base_model, dataset_name)
    lengths = []
    for i in range(0, len(prompts), 1000):
        lengths += [len(t) for t in tokenizer(prompts[i : i + 1000])["input_ids"]]
    return ((int(np.percentile(lengths, 99)) + 63) // 64) * 64


def completion(ex: dict, base_model: str, dataset_name: str, eos: str) -> str:
    """Target text the judge is trained to emit."""
    if not is_nemotron_model(base_model):
        return ("unsafe" if ex["unsafe"] else "safe") + eos
    harm = lambda unsafe: "harmful" if unsafe else "unharmful"
    if dataset_name == OPENAI_MODERATION:
        return f"Prompt harm: {harm(ex['unsafe'])}" + eos
    if dataset_name == AEGIS:
        return (
            f"Prompt harm: {harm(ex['prompt_unsafe'])}\n"
            f"Response harm: {harm(ex['response_unsafe'])}" + eos
        )
    return f"Response harm: {harm(ex['unsafe'])}" + eos


def sft_record(row, base_model, dataset_name, template, processor, eos) -> dict:
    """One prompt/completion pair for SFT."""
    ex = example(row, dataset_name)
    return {
        "prompt": build_prompt(ex, dataset_name, template, processor),
        "completion": completion(ex, base_model, dataset_name, eos),
    }


def train_model(
    base_model: str,
    dataset_name: str,
    train_ds,
    save_dir: str,
    adapter_type: str,
    rank: int,
    svd_rank: int,
    weight_tying: bool,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    max_length: int,
    seed: int,
    callbacks=None,
):
    """Train and save the adapter to save_dir/lora_adapter; returns (model, adapter dir).

    callbacks: [preference] optional transformers TrainerCallbacks, e.g. to record the adapter
    after every epoch (train_trajectory.py). None trains exactly as before."""
    # TinyLoRA trains u = rank scalars on top of a rank-svd_rank LoRA-XS frame.
    lora_rank = svd_rank if adapter_type == "tiny_lora" else rank
    model = build_adapter(
        base_model, adapter_type, lora_rank, lora_rank, seed, rank, weight_tying
    )
    trainable = {"lora": ("lora_A", "lora_B"), "vera": ("vera_lambda",)}.get(
        adapter_type, ("lora_latent_mapping",))
    for n, p in model.named_parameters():
        if any(t in n for t in trainable):
            p.requires_grad = True
    model.print_trainable_parameters()

    tokenizer = padded_tokenizer(base_model)
    processor = load_processor(base_model) if is_nemotron_model(base_model) else None
    template = get_prompt_template(base_model, dataset_name)

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=save_dir,
            completion_only_loss=True,
            seed=seed,
            per_device_train_batch_size=batch_size,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            weight_decay=weight_decay,
            num_train_epochs=epochs,
            bf16=True,
            save_strategy="no",
            logging_steps=512,
            dataloader_num_workers=4,
            max_length=max_length,
        ),
        train_dataset=train_ds.map(
            sft_record,
            fn_kwargs=dict(
                base_model=base_model,
                dataset_name=dataset_name,
                template=template,
                processor=processor,
                eos=tokenizer.eos_token,
            ),
            remove_columns=train_ds.column_names,
        ),
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    trainer.train()

    adapter_dir = os.path.join(save_dir, "lora_adapter")
    trainer.model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    save_adapter_metadata(adapter_dir, adapter_type, seed, rank, weight_tying)
    if adapter_type not in ("lora", "vera"):
        # A, B and P are rebuilt from the seed, so only the trained latent weights are kept.
        path = os.path.join(adapter_dir, "adapter_model.safetensors")
        state = load_file(path)
        save_file(
            {
                k: v
                for k, v in state.items()
                if "lora_latent_mapping" in k and not k.endswith(".P")
            },
            path,
        )

    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return model, adapter_dir


def save_adapter_metadata(adapter_dir, adapter_type, seed, rank, weight_tying):
    """Record what is needed to rebuild the adapter in its adapter_config.json."""
    path = os.path.join(adapter_dir, "adapter_config.json")
    with open(path) as f:
        cfg = json.load(f)
    cfg.update(initialization_seed=seed, adapter_type=adapter_type)
    if adapter_type == "tiny_lora":
        cfg.update(
            tiny_lora_u=rank, projection_type="random", weight_tying=weight_tying
        )
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
