"""Compiled triangle/SwiGLU trunk; PyTorch remains the weight owner.

Adapted from abhi0raj/esmfold2-mlx at 593ef3e, under the MIT license.
Copyright (c) 2026 the esmfold2-mlx authors. See esm/models/esmfold2/mlx_backend/LICENSE. Archived experiment, reverted Dec 1, 2026.
"""

from __future__ import annotations

import os
from functools import wraps

import mlx.core as mx

from esm.models.esmfold2.mlx_backend.interop import to_mlx, to_torch

_EPS = 1e-5
_SCALE = 256.0


def _on_gpu(function):
    @wraps(function)
    def call(*args, **kwargs):
        with mx.stream(mx.gpu):
            return function(*args, **kwargs)

    return call


def _triangle(p, z, mask, outgoing):
    n = mx.fast.layer_norm(z, p["ln_w"], p["ln_b"], _EPS)
    projected = n @ p["input"]
    c = projected.shape[-1] // 4
    a = projected[..., :c].transpose(0, 3, 1, 2)
    a = a * mx.sigmoid(projected[..., 2 * c : 3 * c].transpose(0, 3, 1, 2))
    b = projected[..., c : 2 * c].transpose(0, 3, 1, 2)
    b = b * mx.sigmoid(projected[..., 3 * c :].transpose(0, 3, 1, 2))
    if mask is not None:
        a, b = a * mask[:, None], b * mask[:, None]
    contracted = a @ b.swapaxes(2, 3) if outgoing else a.swapaxes(2, 3) @ b
    eps = _EPS / _SCALE**2 if z.dtype == mx.float16 else _EPS
    mixed = (
        mx.fast.layer_norm(
            contracted.transpose(0, 2, 3, 1), p["mix_w"], p["mix_b"], eps
        )
        @ p["emit"]
    )
    return mixed * mx.sigmoid(n @ p["gate"])


def _forward(params, pair, mask):
    dtype = params[0]["ffn_out"].dtype
    z = pair.astype(dtype)
    if mask is not None:
        mask = mask.astype(dtype)
    for p in params:
        z = z + _triangle(p["out"], z, mask, True)
        z = z + _triangle(p["in"], z, mask, False)
        h = mx.fast.layer_norm(z, p["ln_w"], p["ln_b"], _EPS)
        a, b = mx.split(h @ p["ffn_in"], 2, axis=-1)
        z = z + ((a * mx.sigmoid(a)) * b) @ p["ffn_out"]
    return z.astype(mx.float32)


def _half_mm(x, weight):
    """Round GEMM operands/output to half, then resume float32 arithmetic."""
    return (x.astype(mx.float16) @ weight).astype(mx.float32)


def _forward_mixed(params, pair, mask):
    # Preserve sensitive triangle/transition outputs and the late stack.
    # The builder narrows only selected early transition input weights.
    z = pair.astype(mx.float32)
    if mask is not None:
        mask = mask.astype(mx.float32)
    for p in params:
        z = z + _triangle(p["out"], z, mask, True)
        z = z + _triangle(p["in"], z, mask, False)
        h = mx.fast.layer_norm(z, p["ln_w"], p["ln_b"], _EPS)
        projected = (
            _half_mm(h, p["ffn_in"])
            if p["ffn_in"].dtype == mx.float16
            else h @ p["ffn_in"]
        )
        a, b = mx.split(projected, 2, axis=-1)
        z = z + ((a * mx.sigmoid(a)) * b) @ p["ffn_out"]
    return z


class MlxTrunk:
    @_on_gpu
    def __init__(self, trunk, dtype: str):
        if dtype != "float16" and os.environ.get("MLX_ENABLE_TF32") != "0":
            raise RuntimeError(
                "float32 and mixed MLX require MLX_ENABLE_TF32=0 before starting Python; "
                "use dtype='float16' explicitly for approximate inference"
            )
        storage = mx.float16 if dtype == "float16" else mx.float32
        # The identical-activation audit found error throughout the stack,
        # especially large transition outputs. Limit half GEMMs to the input
        # projection in the leading sixth (at most eight blocks). No half
        # projection is used in stacks shorter than six blocks.
        # This is an experimental policy, not an error bound; see the audit
        # and expanded numerical results in analysis/macos_mlx_precision/.
        half_blocks = min(8, len(trunk.blocks) // 6) if dtype == "mixed" else 0
        self.half_matmuls_per_call = (
            10 * len(trunk.blocks) if dtype == "float16" else half_blocks
        )

        def array(t, *, half=False):
            return to_mlx(t.detach()).astype(mx.float16 if half else storage)

        def triangle(tri):
            engine = tri._engine
            if engine.norm_start.eps != _EPS or engine.norm_mix.eps != _EPS:
                raise ValueError("nonstandard triangle LayerNorm epsilon")
            w = to_mlx(engine.proj_bundle.weight.detach()).T
            c = engine.latent_channels
            if dtype == "float16":
                # Prevent half-precision contraction overflow. The following
                # LayerNorm uses eps / SCALE**2 to preserve its algebra.
                w = mx.concatenate([w[:, :c] / _SCALE, w[:, c:]], axis=-1)
            return {
                "ln_w": array(engine.norm_start.weight),
                "ln_b": array(engine.norm_start.bias),
                "input": w.astype(storage),
                "mix_w": array(engine.norm_mix.weight),
                "mix_b": array(engine.norm_mix.bias),
                "emit": array(engine.proj_emit.weight).T,
                "gate": array(engine.proj_gate.weight).T,
            }

        self.params = []
        for index, block in enumerate(trunk.blocks):
            transition = block.pair_transition
            if transition.norm.eps != _EPS:
                raise ValueError("nonstandard transition LayerNorm epsilon")
            self.params.append(
                {
                    "out": triangle(block.tri_mul_out),
                    "in": triangle(block.tri_mul_in),
                    "ln_w": array(transition.norm.weight),
                    "ln_b": array(transition.norm.bias),
                    "ffn_in": array(
                        transition.ffn.w12.weight, half=index < half_blocks
                    ).T,
                    "ffn_out": array(transition.ffn.w3.weight).T,
                }
            )
        mx.eval(self.params)
        self._forward = mx.compile(_forward_mixed if dtype == "mixed" else _forward)

    @_on_gpu
    def __call__(self, pair, mask):
        out = self._forward(
            self.params, to_mlx(pair), None if mask is None else to_mlx(mask)
        )
        mx.eval(out)
        if not bool(mx.all(mx.isfinite(out)).item()):
            raise RuntimeError("nonfinite MLX trunk output")
        return to_torch(out)
