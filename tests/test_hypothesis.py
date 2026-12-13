"""Our w and (c, q) agree with Lamb et al.'s own quantiser and certificate file."""

import json

import numpy as np
import pytest
import torch
from conftest import build

from preference.coords import adapter_units, dim, get_w, set_w
from preference.hypothesis import read_certificate, unpack_codes, weights


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_unpack_inverts_pack(bits):
    from quantisation import pack_codes

    qmax = (1 << (bits - 1)) - 1
    q = torch.randint(-qmax, qmax + 1, (101,))
    np.testing.assert_array_equal(unpack_codes(pack_codes(q, bits), 101, bits), q.numpy())


@pytest.mark.parametrize(
    "weight_tying,global_scale,bits",
    [(True, True, 2), (True, True, 4), (True, True, 8), (True, False, 3), (False, False, 4)],
)
def test_certificate_decodes_to_deployed_adapter(tmp_path, weight_tying, global_scale, bits):
    """Decode Lamb's certificate to (c, q): c q, in our unit order, is the adapter they deploy."""
    from quantisation import quantise_tinylora

    model = build(u=2, weight_tying=weight_tying, dtype=torch.bfloat16)
    units = adapter_units(model, weight_tying)
    rng = np.random.default_rng(bits)
    # trained-looking v: different magnitudes per layer
    set_w(units, torch.tensor(rng.standard_normal(dim(units)) * rng.uniform(0.01, 0.2, dim(units))))
    details = quantise_tinylora(model, bits, weight_tying, global_scale, str(tmp_path))
    json.dumps(details)  # what run_pipeline.py stores

    q, scales = read_certificate(str(tmp_path), details)
    assert len(q) == dim(units) == details["total_params"]
    assert len(scales) == (1 if global_scale else details["num_units"])
    qmax = (1 << (bits - 1)) - 1
    assert np.abs(q).max() <= qmax
    w = weights(q, scales, details["num_units"])
    deployed = get_w(units).numpy()  # quantise_tinylora wrote bf16(c q) back into v
    np.testing.assert_array_equal(torch.tensor(w).to(torch.bfloat16).double().numpy(), deployed)
