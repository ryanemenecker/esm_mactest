"""Compact, masked atom pooling. Metadata is O(atoms + tokens), never dense."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

from . import tensor_key
from .interop import to_mlx, to_torch


def build_segments(
    indices: Tensor, n_tokens: int, mask: Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """CSR indices/offsets support holes, empty tokens and unsorted atoms."""
    if indices.ndim != 2 or indices.shape != mask.shape or n_tokens < 1:
        raise ValueError("invalid atom mapping shape or token count")
    if indices.dtype not in (torch.int32, torch.int64) or mask.dtype != torch.bool:
        raise ValueError("atom mapping must be integer with a boolean mask")
    b, a = indices.shape
    if not b or a >= 2**31 or n_tokens >= 2**31:
        raise ValueError("unsupported atom mapping size")
    ids = indices.detach().cpu().numpy()
    valid = mask.detach().cpu().numpy()
    ordered = np.zeros((b, a), dtype=np.uint32)
    offsets = np.zeros((b, n_tokens + 1), dtype=np.uint32)
    for batch in range(b):
        positions = np.flatnonzero(valid[batch])
        tokens = ids[batch, positions]
        if np.any(tokens < 0) or np.any(tokens >= n_tokens):
            raise ValueError("unmasked atom index is outside the token range")
        order = np.argsort(tokens, kind="stable")
        ordered[batch, : len(positions)] = positions[order]
        offsets[batch, 1:] = np.cumsum(
            np.bincount(tokens, minlength=n_tokens), dtype=np.uint32
        )
    return ordered, offsets


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="esm_compact_atom_mean",
        input_names=["values", "indices", "offsets"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            if (i >= B * L * D) return;
            uint row = i / D, channel = i % D;
            uint batch = row / L, token = row % L;
            uint lo = offsets[batch * (L + 1) + token];
            uint hi = offsets[batch * (L + 1) + token + 1];
            float sum = 0.0f;
            for (uint p = lo; p < hi; ++p) {
                uint atom = indices[batch * A + p];
                float v = float(values[(ulong(batch) * A + atom) * D + channel]);
                sum += (RELU && v < 0.0f) ? 0.0f : v;
            }
            out[i] = T(sum / float(metal::max(hi - lo, 1u)));
        """,
    )


def compact_atom_pool(
    values: Tensor,
    indices: Tensor,
    n_tokens: int,
    mask: Tensor,
    *,
    cache: dict | None = None,
    relu: bool = False,
) -> Tensor:
    """Inference-only MPS mean; the caller retains the PyTorch fallback."""
    import mlx.core as mx

    with mx.stream(mx.gpu):
        return _compact_atom_pool(
            values, indices, n_tokens, mask, cache=cache, relu=relu
        )


def _compact_atom_pool(values, indices, n_tokens, mask, *, cache, relu):
    import mlx.core as mx

    if (
        values.ndim != 3
        or values.device.type != "mps"
        or values.dtype not in (torch.float16, torch.float32)
        or indices.device != values.device
        or mask.device != values.device
        or values.shape[:2] != indices.shape
        or values.shape[0] * n_tokens * values.shape[-1] >= 2**32
        or not all(values.shape)
        or torch.is_grad_enabled()
    ):
        raise ValueError("unsupported compact atom pooling input")
    key = (tensor_key(indices), tensor_key(mask), n_tokens)
    slot = None if cache is None else cache.get("mlx_atom_segments")
    if slot is None or slot["key"] != key:
        ordered, offsets = build_segments(indices, n_tokens, mask)
        slot = {
            "key": key,
            "indices": mx.array(ordered),
            "offsets": mx.array(offsets),
            # Retain sources so their identities/storage cannot be recycled
            # while this per-fold metadata cache is live.
            "sources": (indices, mask),
        }
        mx.eval(slot["indices"], slot["offsets"])
        if cache is not None:
            cache["mlx_atom_segments"] = slot
    x = to_mlx(values.contiguous())
    b, a, d = values.shape
    out = _kernel()(
        inputs=[x, slot["indices"], slot["offsets"]],
        template=[
            ("T", x.dtype),
            ("B", b),
            ("A", a),
            ("L", n_tokens),
            ("D", d),
            ("RELU", relu),
        ],
        grid=(b * n_tokens * d, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, n_tokens, d)],
        output_dtypes=[x.dtype],
    )[0]
    return to_torch(out)
