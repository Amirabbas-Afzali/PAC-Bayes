"""Merge an adapter into its base model and run greedy vLLM inference on it."""

import gc
import json
import os

import torch
from vllm import LLM, SamplingParams

from utils.models import is_nemotron_model, load_processor, load_tokenizer
from utils.prompts import parse_output


def merge_and_save(model, base_model: str, out_dir: str) -> str:
    """Merge the adapter into the base weights on CPU, save it, and free the GPU for vLLM."""
    from accelerate.hooks import remove_hook_from_submodules
    from llmcompressor.core import reset_session

    reset_session()
    remove_hook_from_submodules(model.get_base_model())
    # Quantisation can leave CUDA tensors as plain attributes that .to("cpu") misses.
    for module in model.modules():
        for attr, obj in list(vars(module).items()):
            if isinstance(obj, torch.Tensor) and obj.is_cuda:
                setattr(module, attr, obj.cpu())
    model.to("cpu")
    merged = model.merge_and_unload()

    path = os.path.join(out_dir, "merged_model")
    merged.save_pretrained(path, safe_serialization=True)
    cfg_path = os.path.join(path, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg.pop("quantization_config", None)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    if is_nemotron_model(base_model):
        load_processor(base_model).save_pretrained(path)
    else:
        load_tokenizer(base_model, fix_mistral_regex=True).save_pretrained(path)

    del merged, model
    gc.collect()
    # vLLM needs the GPU memory back, so release anything still pinning it.
    for obj in gc.get_objects():
        try:
            if isinstance(obj, torch.Tensor) and obj.is_cuda:
                obj.data = torch.empty(0, device="cpu")
        except ReferenceError:  # dead weakref proxies
            pass
    torch._C._cuda_clearCublasWorkspaces()
    gc.collect()
    torch.cuda.empty_cache()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return path


def run_vllm(model_path: str, prompts, max_model_len: int, sampling: SamplingParams):
    """Greedy vLLM generation over all GPUs; returns the first completion of each prompt."""
    free, total = torch.cuda.mem_get_info()
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=max(min(0.85, free / total - 0.05), 0.3),
        max_model_len=max_model_len,
        tensor_parallel_size=torch.cuda.device_count(),
    )
    outputs = [out.outputs[0] for out in llm.generate(list(prompts), sampling)]
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


def zero_one_losses(model_path, prompts, safe_labels, max_model_len, dataset_name):
    """1.0 where the judge's verdict differs from the label (unparseable output counts as wrong)."""
    outputs = run_vllm(
        model_path,
        prompts,
        max_model_len,
        SamplingParams(max_tokens=20, temperature=0.0),
    )
    return [
        float(parse_output(o.text, dataset_name) != y)
        for o, y in zip(outputs, safe_labels)
    ]
