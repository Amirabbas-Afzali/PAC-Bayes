"""LoRA-XS forward pass and merge, adapted from https://github.com/MohammadrezaBanaei/LoRA-XS (Bałazy et al., 2024)."""

import torch
import torch.nn.functional as F


def _base(self, x):
    w = self.weight.T if self.fan_in_fan_out else self.weight
    return F.linear(x, w, bias=self.bias)


def get_delta_weight(self, adapter) -> torch.Tensor:
    """B @ R @ A * scaling, where R is the latent map."""
    delta = (
        self.lora_B[adapter].weight
        @ self.default_lora_latent_mapping.weight
        @ self.lora_A[adapter].weight
    )
    return (delta.T if self.fan_in_fan_out else delta) * self.scaling[adapter]


def forward_latent(self, x: torch.Tensor):
    adapter = self.active_adapter[0]
    if adapter not in self.lora_A.keys():
        return _base(self, x)
    if self.disable_adapters:
        if self.r[adapter] > 0 and self.merged:
            self.unmerge()
        return _base(self, x).to(x.dtype)
    result = _base(self, x)
    if self.r[adapter] > 0 and not self.merged:
        h = self.lora_A[adapter](
            self.lora_dropout[adapter](x.to(self.lora_A[adapter].weight.dtype))
        )
        result += (
            self.lora_B[adapter](self.default_lora_latent_mapping(h))
            * self.scaling[adapter]
        )
    return result.to(x.dtype)
