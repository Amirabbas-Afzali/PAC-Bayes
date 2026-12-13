"""LoRA-XS initialisation, adapted from https://github.com/MohammadrezaBanaei/LoRA-XS (Bałazy et al., 2024)."""

import types

import peft
import torch
from peft.tuners.lora import LoraLayer
from peft.utils import _get_submodules
from sklearn.decomposition import TruncatedSVD

from .latent_utils import forward_latent, get_delta_weight


def svd_factors(weight: torch.Tensor, rank: int, n_iter: int, random_state: int):
    """Truncated SVD of weight^T as (encoder W^T V, decoder V^T), in weight's dtype and device."""
    w_t = weight.T.cpu().detach().numpy()
    svd = TruncatedSVD(n_components=rank, n_iter=n_iter, random_state=random_state)
    svd.fit(w_t)
    as_tensor = lambda a: torch.tensor(a, dtype=weight.dtype, device=weight.device)
    return as_tensor(svd.transform(w_t)), as_tensor(svd.components_)


def find_and_initialize(model, lora_config, rank: int, n_iter: int, random_state: int):
    """Freeze each LoRA layer's A, B to SVD factors of its base weight and add an r x r latent map."""
    found = False
    for key in [key for key, _ in model.named_modules()]:
        if not any(key.endswith(t) for t in lora_config.target_modules):
            continue
        _, target, _ = _get_submodules(model, key)
        if not isinstance(target, LoraLayer):  # excluded from PEFT, e.g. a vision tower
            continue
        if not isinstance(target, peft.tuners.lora.Linear):
            raise NotImplementedError("LoRA-XS supports peft.tuners.lora.Linear only.")
        found = True
        enc, dec = svd_factors(target.weight, rank, n_iter, random_state)
        target.lora_B.default.weight = torch.nn.Parameter(dec.T, requires_grad=False)
        target.lora_A.default.weight = torch.nn.Parameter(enc.T, requires_grad=False)
        target.forward = types.MethodType(forward_latent, target)
        target.get_delta_weight = types.MethodType(get_delta_weight, target)
        latent = torch.nn.Linear(lora_config.r, lora_config.r, bias=False)
        torch.nn.init.normal_(latent.weight, mean=0, std=0.00001)
        target.default_lora_latent_mapping = latent.to(
            target.lora_A.default.weight.device
        )
    if not found:
        raise ValueError(
            f"No target modules {lora_config.target_modules} in the model."
        )
