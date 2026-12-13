"""The adapter coordinates w in R^u: the vectors Lamb et al.'s quantiser rounds, in its code order.

For TinyLoRA (LoRA-T / LoRA-GT) a unit is one layer's shared v when weight-tied, else one module's v;
the codes are written unit by unit, tied units sorted by layer (quantisation.quantise_tinylora).
For LoRA-XS a unit is one module's r x r latent matrix, flattened row-major, in module order.
LoRA-XS is quantised by GPTQ in Hadamard-rotated coordinates with one scale per tensor, so its
certificate does not live on the single-scale grid c q used here; only the Fisher applies to it as is.

Every map here keeps Phi(0) = 0: with all units zero the adapted model is the reference model.
"""

import torch
from torch import nn

from adapters.tiny_lora import TinyLoRAMapping, layer_index


def adapter_units(model, weight_tying: bool) -> list[tuple[str, nn.Parameter]]:
    """(unit key, parameter) for every coordinate block of w, in the quantiser's code order."""
    mappings = [
        (name, m.default_lora_latent_mapping)
        for name, m in model.named_modules()
        if hasattr(m, "default_lora_latent_mapping")
    ]
    if not mappings:
        raise ValueError("No LoRA-XS or TinyLoRA latent maps in the model.")
    if isinstance(mappings[0][1], TinyLoRAMapping):
        units = {}
        for name, mapping in mappings:
            key = layer_index(name) if weight_tying else name
            if key in units and units[key] is not mapping.v:
                raise ValueError(f"Unit {key!r} has two different v; is the model weight-tied?")
            units.setdefault(key, mapping.v)
        keys = sorted(units) if weight_tying else list(units)
        return [(str(k), units[k]) for k in keys]
    if weight_tying:
        raise ValueError("weight_tying applies to TinyLoRA only.")
    return [(name, mapping.weight) for name, mapping in mappings]


def dim(units) -> int:
    return sum(p.numel() for _, p in units)


def get_w(units) -> torch.Tensor:
    """w as a float64 vector on the CPU."""
    return torch.cat([p.detach().double().cpu().flatten() for _, p in units])


@torch.no_grad()
def set_w(units, w) -> None:
    """Write w (any float vector of length dim(units)) into the units, in place."""
    w = torch.as_tensor(w).flatten()
    if w.numel() != dim(units):
        raise ValueError(f"w has {w.numel()} entries, the adapter {dim(units)}")
    start = 0
    for _, p in units:
        n = p.numel()
        p.copy_(w[start : start + n].view_as(p).to(device=p.device, dtype=p.dtype))
        start += n


def flat_grad(units) -> torch.Tensor:
    """The gradient stored in the units' .grad, as one float64 vector (zeros where None)."""
    return torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p)).detach().double().cpu().flatten()
            for _, p in units
        ]
    )
