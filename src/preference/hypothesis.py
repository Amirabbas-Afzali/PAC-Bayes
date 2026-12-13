"""Read a TinyLoRA (LoRA-T / LoRA-GT) certificate back into its integer codes q and scales c.

quantisation.quantise_tinylora writes  pack_codes(q, bits) + raw bytes of the scale tensor,
Brotli-compressed, with the codes unit by unit in coords.adapter_units order. Each code is stored as
q + 2^(bits-1) in `bits` bits, least significant bits first.
"""

import os

import brotli
import numpy as np
import torch


def unpack_codes(buf: bytes, count: int, bits: int) -> np.ndarray:
    """Inverse of quantisation.pack_codes for `count` codes."""
    acc, n_acc, out, it = 0, 0, [], iter(buf)
    mask, offset = (1 << bits) - 1, 1 << (bits - 1)
    while len(out) < count:
        while n_acc < bits:
            acc |= next(it) << n_acc
            n_acc += 8
        out.append((acc & mask) - offset)
        acc >>= bits
        n_acc -= bits
    return np.array(out, dtype=np.int64)


def decode_stream(stream: bytes, total_params: int, bits: int, num_scales: int,
                  dtype=torch.bfloat16) -> tuple[np.ndarray, np.ndarray]:
    """(q, scales) from the raw (decompressed) certificate stream."""
    code_bytes = (total_params * bits + 7) // 8
    q = unpack_codes(stream[:code_bytes], total_params, bits)
    scale_raw = stream[code_bytes:]
    itemsize = torch.empty((), dtype=dtype).element_size()
    if len(scale_raw) != num_scales * itemsize:
        raise ValueError(f"expected {num_scales} scales of {itemsize} bytes, got {len(scale_raw)} bytes")
    scales = torch.frombuffer(bytearray(scale_raw), dtype=dtype).double().numpy()
    return q, scales


def read_certificate(cert_dir: str, details: dict, dtype=torch.bfloat16):
    """(q, scales) of a quantised_adapter_{b}bit directory, given its compression_details."""
    with open(os.path.join(cert_dir, "hypothesis_combined.bin.br"), "rb") as f:
        stream = brotli.decompress(f.read())
    if len(stream) * 8 != details["raw_stream_bits"]:
        raise ValueError("stream length does not match compression_details")
    return decode_stream(stream, details["total_params"], details["quant_bits"],
                         details["num_scales"], dtype)


def weights(q: np.ndarray, scales: np.ndarray, num_units: int) -> np.ndarray:
    """w = c q, unit by unit (one scale for all units when len(scales) == 1), in float64."""
    per_unit = len(q) // num_units
    c = np.repeat(scales if len(scales) > 1 else np.repeat(scales, num_units), per_unit)
    return c * q
