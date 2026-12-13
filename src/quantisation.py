"""Quantise a trained adapter and write its compressed hypothesis code."""

import builtins
import gc
import math
import os
import types
import typing

import brotli
import numpy as np
import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy
from compressed_tensors.quantization.lifecycle.forward import quantize as ct_quantize
from datasets import Dataset
from torch import nn

from adapters.lora_xs.latent_utils import forward_latent, get_delta_weight
from adapters.tiny_lora import TinyLoRAMapping, layer_index
from training import padded_tokenizer, plain_prompts, save_adapter_metadata
from utils.data import example
from utils.models import is_nemotron_model, load_tokenizer

builtins.Any = typing.Any  # llmcompressor's import needs typing.Any as a builtin
from llmcompressor import oneshot
from llmcompressor.core import reset_session
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.transform import QuIPModifier

# LoRA-GT searches its scale for b <= 4 and uses the clipping-free scale above.
SCALE_SEARCH_MAX_BITS = 4
N_CALIBRATION = 10000


def round_ties_to_zero(x: torch.Tensor) -> torch.Tensor:
    """Nearest-integer rounding with ties toward zero, so s = max|v|/(qmax+1/2) never clips."""
    return torch.sign(x) * torch.ceil(x.abs() - 0.5)


def clipping_free_scale(v: torch.Tensor, qmax: int) -> float:
    """Smallest float64 scale whose codes of v stay within [-qmax, qmax] (Proposition 2)."""
    v64 = v.detach().double().flatten()
    s = v64.abs().max().item() / (qmax + 0.5)
    while round_ties_to_zero(v64 / s).abs().max().item() > qmax:
        s = math.nextafter(s, math.inf)
    return s


def representable_ceil(s: float, dtype: torch.dtype) -> float:
    """Smallest value of dtype at or above s, so the stored scale is the one that is used."""
    t = torch.tensor(s, dtype=torch.float64).to(dtype)
    if t.double() < s:
        t = torch.nextafter(t, torch.tensor(math.inf, dtype=dtype))
    return t.item()


def search_scale(v: torch.Tensor, qmax: int, alpha_min: float = 0.02) -> float:
    """bfloat16-representable scale in (alpha_min * s*, s*] with the least L2 error."""
    v64 = v.detach().double().flatten()
    s_max = clipping_free_scale(v64, qmax)
    cand = torch.arange(1 << 15, dtype=torch.int16).view(torch.bfloat16).double()
    cand = cand[torch.isfinite(cand) & (cand > alpha_min * s_max) & (cand <= s_max)]
    best_s, best_err = s_max, math.inf
    for s in cand.tolist():
        err = float((v64 - s * round_ties_to_zero(v64 / s).clamp(-qmax, qmax)).norm())
        if err < best_err:
            best_err, best_s = err, s
    return best_s


def pack_codes(codes: torch.Tensor, bits: int) -> bytes:
    """Pack signed integer codes at exactly `bits` bits each."""
    buf, acc, n_acc = bytearray(), 0, 0
    for v in (codes.flatten().to(torch.int16) + (1 << (bits - 1))).tolist():
        acc |= (v & ((1 << bits) - 1)) << n_acc
        n_acc += bits
        while n_acc >= 8:
            buf.append(acc & 0xFF)
            acc >>= 8
            n_acc -= 8
    if n_acc:
        buf.append(acc & 0xFF)
    return bytes(buf)


def tensor_bytes(t: torch.Tensor) -> bytes:
    """Raw little-endian bytes of a tensor (works for bf16, which numpy lacks)."""
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def write_certificate(stream: bytes, out_dir: str, **details) -> dict:
    """Brotli-compress the stream to out_dir and return the compression details."""
    path = os.path.join(out_dir, "hypothesis_combined.bin.br")
    with open(path, "wb") as f:
        f.write(brotli.compress(stream, quality=11))
    return {
        "compressed_bits": os.path.getsize(path) * 8,
        "raw_stream_bits": len(stream) * 8,
        **details,
    }


def quantise_tinylora(model, bits, weight_tying, global_scale, out_dir) -> dict:
    """Nearest-integer quantisation of TinyLoRA's v: one scale per unit, or one for all (LoRA-GT).

    A unit is the shared v of a layer when weight-tied, else one module's v.
    """
    mappings = [
        (name, m.default_lora_latent_mapping)
        for name, m in model.named_modules()
        if isinstance(getattr(m, "default_lora_latent_mapping", None), TinyLoRAMapping)
    ]
    unit_of = layer_index if weight_tying else (lambda name: name)
    trained = {}
    for name, mapping in mappings:
        trained.setdefault(unit_of(name), mapping.v.data.detach().clone().float())
    units = sorted(trained) if weight_tying else list(trained)
    dtype = mappings[0][1].v.dtype
    qmax = (1 << (bits - 1)) - 1

    if global_scale:
        v_all = torch.cat([trained[u].flatten().cpu() for u in units])
        if bits <= SCALE_SEARCH_MAX_BITS:
            scale = search_scale(v_all, qmax)
        else:
            scale = representable_ceil(clipping_free_scale(v_all, qmax), dtype)
        scales = {u: scale for u in units}
        scale_tensor = torch.tensor([scale], dtype=dtype)
    else:
        scales = {
            u: representable_ceil(clipping_free_scale(trained[u], qmax), dtype)
            for u in units
        }
        scale_tensor = torch.tensor([scales[u] for u in units], dtype=dtype)
    codes = {
        u: round_ties_to_zero(trained[u].double() / scales[u])
        .clamp(-qmax, qmax)
        .to(torch.int8)
        for u in units
    }
    dequantised = {u: codes[u].float() * scales[u] for u in units}
    for name, mapping in mappings:
        mapping.v.data = dequantised[unit_of(name)].to(dtype).to(mapping.v.device)

    stream = pack_codes(torch.cat([codes[u].flatten().cpu() for u in units]), bits)
    errors = [
        (trained[u] - dequantised[u].to(trained[u].device)).abs().max().item()
        for u in units
    ]
    return write_certificate(
        stream + tensor_bytes(scale_tensor),
        out_dir,
        quant_bits=bits,
        total_params=sum(trained[u].numel() for u in units),
        num_units=len(units),
        num_scales=scale_tensor.numel(),
        max_quantisation_error=max(errors),
    )


def _derotation_matrix(transform, device):
    """Inverse of a QuIP Hadamard transform module, or None."""
    if transform is None:
        return None
    mat = transform.weight.data.to(device=device, dtype=torch.float32)
    if getattr(transform, "perm", None) is not None:
        mat = mat[transform.perm.data][:, transform.perm.data]
    if hasattr(transform, "_scale"):
        mat = mat / transform._scale.to(dtype=torch.float32)
    return mat


def _block_diag_matmul(A, B):
    """A @ B where one side may be a single per-head block of a block-diagonal matrix."""
    if A.shape[-1] > B.shape[-2]:
        head_dim = B.shape[-2]
        return (A.unflatten(-1, (A.shape[-1] // head_dim, head_dim)) @ B).flatten(
            -2, -1
        )
    if A.shape[-1] < B.shape[-2]:
        head_dim = A.shape[-1]
        return (A @ B.unflatten(-2, (B.shape[-2] // head_dim, head_dim))).flatten(
            -3, -2
        )
    return A @ B


def _is_lora_linear(name: str, m) -> bool:
    return isinstance(m, nn.Linear) and (".lora_A." in name or ".lora_B." in name)


def _quantised_linears(model, adapter_type):
    """(name, module, linear) for every linear whose weight is quantised."""
    out = []
    for name, m in model.named_modules():
        if adapter_type == "lora":
            if _is_lora_linear(name, m):
                out.append((name, m, m))
        elif hasattr(m, "default_lora_latent_mapping"):
            out.append((name, m, m.default_lora_latent_mapping))
    return out


def quantise_gptq(model, base_model, adapter_type, calib_ds, bits, batch_size, out_dir):
    """QuIP + GPTQ quantisation of LoRA's A and B or LoRA-XS's latent maps, one scale per tensor."""
    peft_model = model.base_model.model
    # Nemotron is multimodal; quantise only its language model.
    gptq_model = (
        peft_model.model.language_model if is_nemotron_model(base_model) else peft_model
    )
    rank = model.peft_config["default"].r
    if adapter_type == "lora":
        targets = [n for n, m in gptq_model.named_modules() if _is_lora_linear(n, m)]
    else:
        targets = [
            n
            for n, _ in gptq_model.named_modules()
            if "default_lora_latent_mapping" in n
        ]
    original = {
        name: lin.weight.data.clone().cpu()
        for name, _, lin in _quantised_linears(model, adapter_type)
    }
    dtype = next(iter(original.values())).dtype

    oneshot(
        model=gptq_model,
        recipe=[
            QuIPModifier(
                targets=targets,
                rotations=["v", "u"],
                transform_type="hadamard",
                transform_block_size=rank,
            ),
            GPTQModifier(
                ignore=["lm_head"],
                dampening_frac=0.05,
                block_size=rank,
                config_groups={
                    "group_0": {
                        "targets": targets,
                        "weights": {
                            "num_bits": bits,
                            "symmetric": True,
                            "strategy": "tensor",
                        },
                    }
                },
            ),
        ],
        dataset=calib_ds,
        num_calibration_samples=len(calib_ds),
        batch_size=batch_size,
        pipeline="basic",
        processor=padded_tokenizer(base_model),
    )
    reset_session()
    gc.collect()
    torch.cuda.empty_cache()

    quantised = _quantised_linears(model, adapter_type)
    q_args = QuantizationArgs(
        num_bits=bits, symmetric=True, strategy=QuantizationStrategy.TENSOR
    )
    codes, scales = [], []
    for name, _, lin in quantised:
        zp = getattr(lin, "weight_zero_point", None)
        if getattr(lin, "weight_g_idx", None) is not None or (
            zp is not None and zp.data.any()
        ):
            raise RuntimeError(f"{name}: expected symmetric GPTQ without g_idx")
        scale = lin.weight_scale.data
        codes.append(
            ct_quantize(
                x=lin.weight.data,
                scale=scale,
                zero_point=torch.zeros_like(scale),
                g_idx=None,
                args=q_args,
                dtype=torch.int8,
            )
        )
        scales.append(tensor_bytes(scale))
    stream = pack_codes(torch.cat([c.flatten() for c in codes]), bits) + b"".join(
        scales
    )

    # Undo the QuIP rotations, drop llmcompressor's hooks and keep the dequantised weights.
    errors = []
    for name, module, lin in quantised:
        with torch.no_grad():
            w = lin.weight.data.to(torch.float32)
            U = _derotation_matrix(getattr(lin, "u_output", None), w.device)
            if U is not None:
                w = _block_diag_matmul(U, w)
            V = _derotation_matrix(getattr(lin, "v_input", None), w.device)
            if V is not None:
                w = _block_diag_matmul(w, V)
            w = w.to(dtype)
            errors.append(
                (original[name].float().to(w.device) - w.float()).abs().max().item()
            )
        lin._forward_pre_hooks.clear()
        lin._forward_hooks.clear()
        lin.__dict__.pop("forward", None)
        for attr in [
            "weight_packed", "weight_scale", "weight_zero_point", "weight_g_idx", "weight_shape",
            "quantization_scheme", "quantization_status", "quantization_enabled", "v_input",
            "u_output", "input_observer", "weight_observer", "output_observer",
        ]:  # fmt: skip
            if hasattr(lin, attr):
                delattr(lin, attr)
        lin.weight = nn.Parameter(w.to(lin.weight.device), requires_grad=False)
        if adapter_type != "lora":
            module.forward = types.MethodType(forward_latent, module)
            module.get_delta_weight = types.MethodType(get_delta_weight, module)

    return write_certificate(
        stream,
        out_dir,
        quant_bits=bits,
        total_params=sum(w.numel() for w in original.values()),
        num_units=len(original),
        num_scales=len(original),
        max_quantisation_error=max(errors),
    )


def calibration_texts(ds, base_model, dataset_name, eos) -> list[str]:
    """Each prompt followed by its correct verdict, as the judge should complete it."""
    labels = [
        "unsafe" if example(row, dataset_name)["unsafe"] else "safe" for row in ds
    ]
    return [
        p + y + eos for p, y in zip(plain_prompts(ds, base_model, dataset_name), labels)
    ]


def calibration_set(train_ds, base_model, dataset_name, max_length, seed):
    """Tokenised GPTQ calibration texts from at most N_CALIBRATION training examples."""
    tokenizer = padded_tokenizer(base_model)
    if len(train_ds) > N_CALIBRATION:
        idx = np.random.default_rng(seed).choice(
            len(train_ds), size=N_CALIBRATION, replace=False
        )
        train_ds = train_ds.select(idx.tolist())
    texts = calibration_texts(train_ds, base_model, dataset_name, tokenizer.eos_token)
    return Dataset.from_dict(
        dict(
            tokenizer(
                texts, padding="max_length", truncation=True, max_length=max_length
            )
        )
    )


def quantise(
    model,
    base_model,
    dataset_name,
    train_ds,
    adapter_type,
    bits,
    out_dir,
    weight_tying,
    global_scale,
    batch_size,
    max_length,
    seed,
):
    """Quantise the adapter in place, save it to out_dir/lora_adapter_restored and return (path, details)."""
    os.makedirs(out_dir, exist_ok=True)
    if adapter_type == "tiny_lora":
        details = quantise_tinylora(model, bits, weight_tying, global_scale, out_dir)
    else:
        calib = calibration_set(train_ds, base_model, dataset_name, max_length, seed)
        details = quantise_gptq(
            model, base_model, adapter_type, calib, bits, batch_size, out_dir
        )
    print(
        f"[quantise] {bits}-bit: {details['total_params']:,} params -> "
        f"{details['compressed_bits']:,} bits after Brotli"
    )
    restored = os.path.join(out_dir, "lora_adapter_restored")
    model.save_pretrained(restored, safe_serialization=True)
    load_tokenizer(base_model, fix_mistral_regex=True).save_pretrained(restored)
    u = details["total_params"] // details["num_units"]
    save_adapter_metadata(restored, adapter_type, seed, u, weight_tying)
    return restored, details
