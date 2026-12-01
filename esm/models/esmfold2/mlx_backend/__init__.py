"""Optional MLX inference dispatch. Importing this module never imports MLX."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, cast
from weakref import WeakKeyDictionary

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class MlxOptions:
    dtype: str = "float32"
    max_tokens: int = 512
    atom_pooling: bool = False

    def __post_init__(self) -> None:
        if self.dtype not in ("float16", "float32"):
            raise ValueError("MLX dtype must be 'float16' or 'float32'")
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 1
        ):
            raise ValueError("MLX max_tokens must be a positive integer")


# Compiled functions and derived weights are not torch state. Weak keys keep
# them out of checkpoints/deepcopies and release them when their owner dies.
_trunks: WeakKeyDictionary[nn.Module, tuple[tuple, Any]] = WeakKeyDictionary()
_stats: WeakKeyDictionary[nn.Module, dict[str, Any]] = WeakKeyDictionary()
_warned: set[tuple[str, str]] = set()


def configure(
    model: nn.Module,
    enabled: bool = True,
    *,
    dtype: str = "float32",
    max_tokens: int = 512,
    atom_pooling: bool = False,
) -> None:
    """Enable inference dispatch without replacing registered torch modules."""
    from esm.models.esmfold2.layers import EsmFold2AtomEncoder, FoldingTrunk

    options = MlxOptions(dtype, max_tokens, atom_pooling) if enabled else None
    for module in model.modules():
        if isinstance(module, (FoldingTrunk, EsmFold2AtomEncoder)):
            module._mlx_options = options
            clear_cache(module)
            _stats.pop(module, None)


def clear_cache(module: nn.Module) -> None:
    """Release derived GPU weights before a device move or checkpoint load."""
    _trunks.pop(module, None)


def stats(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Per-module counters; successful calls prove that MLX actually ran."""
    return {
        name: dict(_stats[module])
        for name, module in model.named_modules()
        if module in _stats
    }


def tensor_key(tensor: Tensor) -> tuple:
    try:
        version = tensor._version
    except RuntimeError:  # inference tensors have no version counter
        version = None
    return (
        id(tensor),
        tensor.data_ptr(),
        version,
        tensor.shape,
        tensor.dtype,
        tensor.device,
    )


def _record(module: nn.Module, field: str, reason: str | None = None) -> None:
    entry = _stats.setdefault(
        module,
        {"trunk_calls": 0, "pool_calls": 0, "fallbacks": 0, "last_fallback": None},
    )
    entry[field] += 1
    if reason is not None:
        entry["last_fallback"] = reason


def _eligible(module: nn.Module, tensor: Tensor) -> bool:
    if module.training or torch.is_grad_enabled() or torch.compiler.is_compiling():
        clear_cache(module)
        _record(module, "fallbacks", "training, autograd, or torch.compile")
        return False
    if tensor.device.type != "mps" or tensor.dtype not in (
        torch.float16,
        torch.float32,
    ):
        _record(module, "fallbacks", "unsupported device or dtype")
        return False
    if torch.is_autocast_enabled("mps"):
        _record(module, "fallbacks", "MPS autocast")
        return False
    return True


def _failure(module: nn.Module, kind: str, error: Exception) -> None:
    clear_cache(module)
    _record(module, "fallbacks", str(error))
    key = (kind, str(error))
    if key not in _warned:
        _warned.add(key)
        warnings.warn(
            f"ESMFold2 MLX {kind} unavailable ({error}); using PyTorch. "
            "Install the optional backend with pip install 'esm[mlx]'.",
            RuntimeWarning,
            stacklevel=3,
        )


def try_trunk(module: nn.Module, pair: Tensor, mask: Tensor | None) -> Tensor | None:
    """Return None whenever the original torch implementation should run."""
    options = cast(MlxOptions | None, module._mlx_options)
    if options is None or not _eligible(module, pair):
        return None
    if (
        pair.ndim != 4
        or pair.shape[1] != pair.shape[2]
        or not module.blocks
        or pair.shape[1] > options.max_tokens
        or pair.shape[0] * pair.shape[1] ** 2 > options.max_tokens**2
        or (
            mask is not None
            and (mask.shape != pair.shape[:-1] or mask.device != pair.device)
        )
    ):
        _record(module, "fallbacks", "shape or pair-memory budget")
        return None
    parameters = list(module.parameters())
    if pair.dtype != torch.float32 or any(
        p.dtype != torch.float32 or p.device != pair.device for p in parameters
    ):
        _record(
            module, "fallbacks", "trunk requires float32 torch parameters and inputs"
        )
        return None
    parameter_key = tuple(tensor_key(p) for p in parameters)
    key = (
        parameter_key,
        tuple(m.eps for m in module.modules() if isinstance(m, nn.LayerNorm)),
    )
    # Inference-mode parameters can change without a version increment.
    cacheable = all(k[2] is not None for k in parameter_key)
    try:
        from ._trunk import MlxTrunk

        cached = _trunks.get(module)
        if not cacheable or cached is None or cached[0] != key:
            runner = MlxTrunk(module, options.dtype)
            if cacheable:
                _trunks[module] = (key, runner)
        else:
            runner = cached[1]
        out = runner(pair, mask)
        _record(module, "trunk_calls")
        return out
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        _failure(module, "trunk", error)
        return None


def try_pool(
    module: nn.Module,
    values: Tensor,
    indices: Tensor,
    n_tokens: int,
    mask: Tensor,
    cache: dict | None,
) -> Tensor | None:
    options = cast(MlxOptions | None, module._mlx_options)
    if options is None or not options.atom_pooling or not _eligible(module, values):
        return None
    try:
        from ._pool import compact_atom_pool

        out = compact_atom_pool(values, indices, n_tokens, mask, cache=cache, relu=True)
        _record(module, "pool_calls")
        return out
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        _failure(module, "atom pooling", error)
        return None
