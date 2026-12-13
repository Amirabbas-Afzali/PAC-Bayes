"""TinyLoRA: LoRA-XS with its trainable r x r matrix replaced by sum_i v_i P_i over u fixed random P_i."""

import math
import re

import torch
import torch.nn.functional as F
from torch import nn


class TinyLoRAMapping(nn.Module):
    """Latent map R = sum_i v_i P_i, with v trainable (or shared) and P a fixed buffer."""

    def __init__(self, r: int, u: int, generator: torch.Generator, shared_v=None):
        super().__init__()
        self.v = shared_v if shared_v is not None else init_v(u, generator)
        self.register_buffer(
            "P", torch.randn(u, r, r, generator=generator) / math.sqrt(u)
        )

    @property
    def weight(self):
        return torch.einsum("i,ijk->jk", self.v, self.P)

    def forward(self, x):
        return F.linear(x, self.weight)


def init_v(u: int, generator: torch.Generator) -> nn.Parameter:
    v = nn.Parameter(torch.zeros(u))
    v.data.normal_(mean=0, std=1e-5, generator=generator)
    return v


def layer_index(module_name: str) -> int:
    """Transformer layer of a module named like '...layers.3.self_attn.q_proj'."""
    return int(re.search(r"layers\.(\d+)\.", module_name).group(1))


def replace_latent_with_tinylora(
    model, svd_rank: int, u: int, seed: int, weight_tying: bool
):
    """Swap every LoRA-XS latent map for a TinyLoRA map; tied maps share one v per layer."""
    generator = torch.Generator().manual_seed(seed)
    shared = {}
    for name, module in model.named_modules():
        old = getattr(module, "default_lora_latent_mapping", None)
        if not isinstance(old, nn.Linear):
            continue
        v = None
        if weight_tying:
            layer = layer_index(name)
            if layer not in shared:
                shared[layer] = init_v(u, generator)
            v = shared[layer]
        tiny = TinyLoRAMapping(svd_rank, u, generator, shared_v=v)
        module.default_lora_latent_mapping = tiny.to(
            device=old.weight.device, dtype=old.weight.dtype
        )
