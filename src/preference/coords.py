"""The adapter coordinates w in R^u: the vectors Lamb et al.'s quantiser rounds, in its code order.

For TinyLoRA (LoRA-T / LoRA-GT) a unit is one layer's shared v when weight-tied, else one module's v;
the codes are written unit by unit, tied units sorted by layer (quantisation.quantise_tinylora).
For LoRA-XS a unit is one module's r x r latent matrix, flattened row-major, in module order.
LoRA-XS is quantised by GPTQ in Hadamard-rotated coordinates with one scale per tensor, so its
certificate does not live on the single-scale grid c q used here; only the Fisher applies to it as is.
For LoRA a unit is one module's A or B, for VeRA one module's lambda_b or lambda_d, in parameter
order; these are measured from their initial value (A0 random, B0 = 0; lambda_d = d_initial,
lambda_b = 0), recorded on the model by adapters.build (model.pb_origin): w = raw - origin.

Every map here keeps Phi(0) = 0: with all units zero the adapted model is the reference model.
"""

import torch
from torch import nn

from adapters.tiny_lora import TinyLoRAMapping, layer_index


class Units(list):
    """A list of (unit key, parameter) with the origin of w (flat float64, or None for 0)."""

    origin = None


ORIGIN_KEYS = ("lora_A", "lora_B", "vera_lambda_b", "vera_lambda_d")


def find_origin(model):
    """The recorded origin of a LoRA / VeRA model (or of the model a trainer wraps), else None."""
    for m in (model, getattr(model, "module", None)):
        if m is not None and getattr(m, "pb_origin", None) is not None:
            return m.pb_origin
    return None


def _origin_units(model) -> Units:
    """LoRA / VeRA: the trainable adapter parameters and their recorded initial values."""
    origin = find_origin(model)
    if origin is None:
        raise ValueError("LoRA / VeRA model without pb_origin: build it with adapters.build_adapter")
    names = {n.removeprefix("module."): n for n, _ in model.named_parameters()}
    params = dict(model.named_parameters())
    units = Units((k, params[names[k]]) for k in origin if k in names)
    if not units or len(units) != len(origin):
        raise ValueError("pb_origin does not match the model's adapter parameters")
    units.origin = torch.cat([origin[n].flatten() for n, _ in units])
    return units


def adapter_units(model, weight_tying: bool) -> list[tuple[str, nn.Parameter]]:
    """(unit key, parameter) for every coordinate block of w, in the quantiser's code order."""
    if find_origin(model) is not None:
        if weight_tying:
            raise ValueError("weight_tying applies to TinyLoRA only.")
        return _origin_units(model)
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
    """w as a float64 vector on the CPU (measured from the units' origin, if any)."""
    w = torch.cat([p.detach().double().cpu().flatten() for _, p in units])
    origin = getattr(units, "origin", None)
    return w if origin is None else w - origin


@torch.no_grad()
def set_w(units, w) -> None:
    """Write w (any float vector of length dim(units)) into the units, in place."""
    w = torch.as_tensor(w).flatten()
    if w.numel() != dim(units):
        raise ValueError(f"w has {w.numel()} entries, the adapter {dim(units)}")
    origin = getattr(units, "origin", None)
    if origin is not None:
        w = origin + w.double()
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


def origin_fingerprint(units) -> list[float] | None:
    """A few sums of the units' origin (LoRA's A0, VeRA's d_initial), to check a rebuilt frame."""
    o = getattr(units, "origin", None)
    if o is None:
        return None
    o = o.double()
    return [float(o.sum()), float((o * o).sum()), float(o[::997].sum())]
