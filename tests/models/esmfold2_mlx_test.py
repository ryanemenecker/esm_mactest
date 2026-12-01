"""Optional-backend contracts, plus real Metal numerical/interop checks."""

import copy
import gc
import importlib
import importlib.abc
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from esm.models.esmfold2.layers import FoldingTrunk, scatter_atom_to_token
from esm.models.esmfold2.mlx_backend import MlxOptions, _trunks, configure, stats
from esm.models.esmfold2.mlx_backend._pool import build_segments


def test_import_and_cpu_dispatch_do_not_require_mlx():
    probe = """
import importlib.abc, sys, torch
from esm.models.esmfold2.layers import FoldingTrunk
from esm.models.esmfold2.mlx_backend import configure
# Third-party dependencies may probe optional packages at import time.
# Block actual backend-time imports after those dependencies are initialized.
class BlockMlx(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mlx' or fullname.startswith('mlx.'):
            raise AssertionError('optional MLX was imported on the CPU')
sys.meta_path.insert(0, BlockMlx())
assert 'esm.models.esmfold2.mlx_backend._trunk' not in sys.modules
trunk = FoldingTrunk(n_layers=1, d_pair=16).eval()
configure(trunk)
with torch.no_grad():
    assert trunk(torch.randn(1, 5, 5, 16)).shape == (1, 5, 5, 16)
print('CPU_FALLBACK_OK')
"""
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr
    assert "CPU_FALLBACK_OK" in result.stdout


@pytest.mark.parametrize(
    "kwargs",
    [{"dtype": "bf16"}, {"dtype": "mixed"}, {"max_tokens": 0}, {"max_tokens": True}],
)
def test_invalid_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        MlxOptions(**kwargs)


def test_cpu_autograd_and_state_dict_are_preserved():
    torch.manual_seed(0)
    trunk = FoldingTrunk(n_layers=2, d_pair=16).eval()
    keys = set(trunk.state_dict())
    reference = copy.deepcopy(trunk)
    configure(trunk)
    x = torch.randn(1, 5, 5, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    actual, expected = trunk(x), reference(y)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0],
        torch.autograd.grad(expected.sum(), y)[0],
        rtol=0,
        atol=0,
    )
    assert set(trunk.state_dict()) == keys
    assert trunk not in _trunks
    assert stats(trunk)[""]["trunk_calls"] == 0


@pytest.mark.parametrize("fixture", ["tiny_esmfold2", "tiny_esmfold2_experimental"])
def test_model_configuration_preserves_registered_weights(request, fixture):
    model = request.getfixturevalue(fixture)
    before = {name: id(p) for name, p in model.named_parameters()}
    model.set_mlx_backend()
    assert before == {name: id(p) for name, p in model.named_parameters()}
    trunks = [m for m in model.modules() if isinstance(m, FoldingTrunk)]
    assert trunks and all(m._mlx_options is not None for m in trunks)
    model.set_mlx_backend(False)
    assert all(m._mlx_options is None for m in trunks)


def test_compact_metadata_handles_unsorted_atoms_holes_and_empty_tokens():
    indices = torch.tensor([[3, 0, 3, -9, 1, 999], [2, 1, 0, 3, 3, 2]])
    mask = torch.tensor([[1, 1, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    order, offsets = build_segments(indices, 5, mask)
    assert order.shape == (2, 6) and offsets.shape == (2, 6)
    assert order.dtype == offsets.dtype == np.uint32
    assert offsets[0].tolist() == [0, 1, 2, 2, 4, 4]
    assert order[0, :4].tolist() == [1, 4, 0, 2]
    assert not offsets[1].any()
    with pytest.raises(ValueError, match="outside"):
        build_segments(indices, 5, torch.ones_like(mask))


@pytest.fixture
def metal():
    if not torch.backends.mps.is_available():
        pytest.skip("requires an Apple GPU")
    if os.environ.get("MLX_ENABLE_TF32") != "0":
        pytest.skip(
            "run MPS regression tests with MLX_ENABLE_TF32=0 before Python starts"
        )
    return pytest.importorskip("mlx.core")


@pytest.mark.mps
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_metal_trunk_matches_masked_batched_torch_and_does_not_modify_input(
    metal, dtype
):
    torch.manual_seed(3)
    trunk = FoldingTrunk(n_layers=2, d_pair=16).eval().to("mps")
    x = torch.randn(2, 7, 7, 16, device="mps")
    original = x.clone()
    mask = torch.ones(2, 7, 7, dtype=torch.bool, device="mps")
    mask[1, 4:] = False
    mask[1, :, 4:] = False
    with torch.no_grad():
        expected = trunk(x, mask)
        configure(trunk, dtype=dtype)
        actual = trunk(x, mask)
    assert stats(trunk)[""]["trunk_calls"] == 1
    tolerance = 2e-5 if dtype == "float32" else 0.012
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(x, original, atol=0, rtol=0)


@pytest.mark.mps
def test_metal_cache_tracks_weights_loads_device_moves_and_deepcopy(metal):
    torch.manual_seed(4)
    trunk = FoldingTrunk(n_layers=1, d_pair=16).eval().to("mps")
    configure(trunk)
    x = torch.randn(1, 5, 5, 16, device="mps")
    with torch.no_grad():
        trunk(x)
        first = _trunks[trunk][1]
        trunk.blocks[0].pair_transition.ffn.w3.weight.add_(0.05)
        actual = trunk(x)
        assert _trunks[trunk][1] is not first
        reference = copy.deepcopy(trunk)
        assert reference not in _trunks
        configure(reference, False)
        torch.testing.assert_close(actual, reference(x), atol=0.012, rtol=0.012)
        keys = set(trunk.state_dict())
        trunk.load_state_dict(reference.state_dict())
        assert trunk not in _trunks
        trunk(x)
        assert set(trunk.state_dict()) == keys
        trunk.cpu()
        assert trunk not in _trunks


@pytest.mark.mps
def test_metal_oversize_and_autograd_fall_back(metal):
    torch.manual_seed(5)
    trunk = FoldingTrunk(n_layers=1, d_pair=16).eval().to("mps")
    x = torch.randn(1, 9, 9, 16, device="mps")
    with torch.no_grad():
        expected = trunk(x)
        configure(trunk, max_tokens=8)
        torch.testing.assert_close(trunk(x), expected, rtol=0, atol=0)
    assert trunk not in _trunks
    configure(trunk)
    x.requires_grad_()
    trunk(x).sum().backward()
    assert x.grad is not None and bool(x.grad.isfinite().all())
    assert stats(trunk)[""]["trunk_calls"] == 0


@pytest.mark.mps
def test_metal_missing_runtime_preserves_pytorch_fallback(metal, monkeypatch):
    runtime = importlib.import_module("esm.models.esmfold2.mlx_backend._trunk")
    trunk = FoldingTrunk(n_layers=1, d_pair=16).eval().to("mps")
    x = torch.randn(1, 5, 5, 16, device="mps")
    with torch.no_grad():
        expected = trunk(x)
        configure(trunk)

        def missing(*args):
            raise ImportError("test missing MLX installation")

        monkeypatch.setattr(runtime, "MlxTrunk", missing)
        with pytest.warns(RuntimeWarning, match="using PyTorch"):
            actual = trunk(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.mps
def test_half_overflow_uses_original_float32_weights(metal, monkeypatch):
    monkeypatch.setattr("esm.models.esmfold2.mlx_backend._warned", set())
    trunk = FoldingTrunk(n_layers=1, d_pair=16).eval().to("mps")
    x = torch.randn(1, 5, 5, 16, device="mps")
    with torch.no_grad():
        trunk.blocks[0].tri_mul_out._engine.proj_bundle.weight.fill_(1e6)
        expected = trunk(x)
        assert bool(expected.isfinite().all())
        configure(trunk, dtype="float16")
        with pytest.warns(RuntimeWarning, match="nonfinite"):
            actual = trunk(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert stats(trunk)[""]["fallbacks"] == 1


@pytest.mark.mps
def test_mps_autocast_keeps_the_native_precision_path(metal):
    trunk = FoldingTrunk(n_layers=1, d_pair=16).eval().to("mps")
    x = torch.randn(1, 5, 5, 16, device="mps")
    with torch.no_grad(), torch.autocast("mps", dtype=torch.float16):
        expected = trunk(x)
        configure(trunk)
        actual = trunk(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert stats(trunk)[""]["trunk_calls"] == 0
    assert stats(trunk)[""]["last_fallback"] == "MPS autocast"


@pytest.mark.mps
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_compact_metal_pool_matches_reference_and_refreshes_mapping(metal, dtype):
    from esm.models.esmfold2.mlx_backend._pool import compact_atom_pool

    values = torch.randn(2, 7, 6).transpose(1, 2).to(device="mps", dtype=dtype)
    indices = torch.tensor([[3, 0, 3, -9, 1, 999], [2, 1, 0, 3, 3, 2]], device="mps")
    mask = torch.tensor(
        [[1, 1, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.bool, device="mps"
    )
    cache = {}
    with torch.no_grad():
        for change in [False, True]:
            if change:
                indices[0, 0] = 4
                mask[1] = True
            actual = compact_atom_pool(values, indices, 5, mask, cache=cache, relu=True)
            expected = scatter_atom_to_token(
                F.relu(values.float().cpu()), indices.cpu(), 5, mask.cpu()
            ).to(dtype)
            torch.testing.assert_close(actual.cpu(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.mps
def test_dlpack_strides_sharing_and_owner_lifetime(metal):
    from esm.models.esmfold2.mlx_backend.interop import to_mlx, to_torch

    x = torch.arange(48, dtype=torch.float32, device="mps").reshape(6, 8)[::2, ::2]
    expected = x.cpu()
    array = to_mlx(x, copy=False)
    result = to_torch(array)
    assert result.data_ptr() == x.data_ptr()
    assert result.stride() == x.stride()
    del array, x
    gc.collect()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.mps
def test_pool_preserves_valid_nan_and_ignores_masked_nan(metal):
    from esm.models.esmfold2.mlx_backend._pool import compact_atom_pool

    values = torch.tensor(
        [[[float("nan")], [2.0], [float("nan")], [-3.0]]], device="mps"
    )
    ids = torch.tensor([[0, 1, 1, 2]], device="mps")
    mask = torch.tensor([[True, True, False, True]], device="mps")
    with torch.no_grad():
        actual = compact_atom_pool(values, ids, 4, mask, relu=True).cpu()
    assert bool(actual[0, 0].isnan().all())
    torch.testing.assert_close(actual[0, 1:], torch.tensor([[2.0], [0.0], [0.0]]))


@pytest.mark.mps
def test_backend_uses_metal_even_inside_an_mlx_cpu_stream(metal):
    from esm.models.esmfold2.mlx_backend._pool import compact_atom_pool

    trunk = FoldingTrunk(n_layers=1, d_pair=16).eval().to("mps")
    configure(trunk)
    x = torch.randn(1, 5, 5, 16, device="mps")
    with torch.no_grad(), metal.stream(metal.cpu):
        out = trunk(x)
        pooled = compact_atom_pool(
            torch.ones(1, 4, 3, device="mps"),
            torch.tensor([[0, 1, 0, 1]], device="mps"),
            2,
            torch.ones(1, 4, dtype=torch.bool, device="mps"),
        )
    assert out.device.type == pooled.device.type == "mps"
    assert stats(trunk)[""]["trunk_calls"] == 1
    torch.testing.assert_close(pooled.cpu(), torch.ones(1, 2, 3))


@pytest.mark.mps
def test_float32_requires_an_explicit_precision_policy(metal, monkeypatch):
    monkeypatch.delenv("MLX_ENABLE_TF32", raising=False)
    monkeypatch.setattr("esm.models.esmfold2.mlx_backend._warned", set())
    trunk = FoldingTrunk(n_layers=1, d_pair=16).eval().to("mps")
    x = torch.randn(1, 5, 5, 16, device="mps")
    with torch.no_grad():
        expected = trunk(x)
        configure(trunk)
        with pytest.warns(RuntimeWarning, match="MLX_ENABLE_TF32=0"):
            actual = trunk(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.mps
def test_complete_tiny_fold_runs_trunks_and_pooling(metal, tiny_esmfold2):
    from tests.conftest import esmfold2_inputs

    model = tiny_esmfold2.to("mps")
    features, lm = esmfold2_inputs(model)
    features = {k: v.to("mps") for k, v in features.items()}

    def run():
        torch.manual_seed(7)
        torch.mps.manual_seed(7)
        return model(
            **features,
            lm_hidden_states=lm.to("mps"),
            num_loops=1,
            num_diffusion_samples=2,
            num_sampling_steps=2,
        )

    expected = run()
    model.set_mlx_backend(atom_pooling=True)
    actual = run()
    counters = stats(model).values()
    assert sum(c["trunk_calls"] for c in counters) > 0
    assert sum(c["pool_calls"] for c in stats(model).values()) > 0
    assert bool(actual["sample_atom_coords"].isfinite().all())
    torch.testing.assert_close(
        actual["plddt"], expected["plddt"], atol=0.005, rtol=0.005
    )
