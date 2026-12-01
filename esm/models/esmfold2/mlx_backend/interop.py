"""Synchronized Metal DLPack transfers, without a NumPy staging copy."""

from __future__ import annotations

import importlib
from typing import Any

import torch
from torch import Tensor


def to_mlx(tensor: Tensor, *, copy: bool | None = None) -> Any:
    """Import an MPS tensor; copy=None also permits older/private Metal buffers.

    MLX does not wait for PyTorch's producer queue. Preserve strides and retain
    the DLPack owner instead of constructing a temporary NumPy buffer.
    """
    if tensor.device.type != "mps":
        raise ValueError("Metal DLPack import requires an MPS tensor")
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise ValueError("MLX inference transfers cannot detach an autograd graph")
    mx = importlib.import_module("mlx.core")
    torch.mps.synchronize()
    return mx.from_dlpack(tensor.detach(), copy=copy)


def to_torch(array: Any) -> Tensor:
    """Evaluate the MLX producer before sharing its Metal buffer with PyTorch."""
    mx = importlib.import_module("mlx.core")
    mx.eval(array)
    # eval waits on the array's producing stream; synchronization also covers
    # Metal work submitted by a custom kernel on another MLX stream.
    mx.synchronize()
    return torch.from_dlpack(array)
