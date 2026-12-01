# Optional MLX inference on Apple silicon

Install the optional backend in a native arm64 Python 3.12+ environment:

~~~sh
pip install -e '.[mlx]'
~~~

This extra requires PyTorch 2.15+ on Apple silicon and MLX 0.32.3–0.32.x.
The backend is off until explicitly enabled.

For float32 computation, start Python with reduced-precision MLX matrix
multiplication disabled:

~~~sh
MLX_ENABLE_TF32=0 python your_script.py
~~~

Set that variable before Python/MLX starts, rather than changing it after other
MLX computations have run. The backend does not change this process-wide
setting. Without it, float32 MLX dispatch warns and uses PyTorch.

~~~python
from esm.models.esmfold2 import EsmFold2Model

model = EsmFold2Model.from_pretrained(
    "biohub/ESMFold2",
    device="mps",
    esmc_precision="fp32",
).eval()
model.set_mlx_backend()  # float32 trunk stacks; native PyTorch atom pooling

# Existing inference methods and ESMFold2InputBuilder.fold() work as before.
output = model.infer_protein("MQIFVKTLTGKT", num_diffusion_samples=1)

model.set_mlx_backend(False)  # restore native execution and release derived weights
~~~

The standard and experimental model classes expose the same method:

~~~python
model.set_mlx_backend(
    enabled=True,
    dtype="float32",       # or explicit approximate "float16"
    max_tokens=512,        # unchunked MLX pair-memory budget
    atom_pooling=False,    # independently enable compact Metal atom pooling
)
~~~

The mixed-precision experiment was reverted on December 1, 2026: its
1.2–2.0% extra speed did not justify the reduced numerical agreement.
`dtype="mixed"` is rejected. The [precision audit and results](../../analysis/macos_mlx_precision/REPORT.md)
remain archived; float32 MLX, the earlier explicit float16 option, compact
pooling, DLPack transfers, and the PyTorch fallback are retained.

Expanded GFP validation also found a seed where float32 MLX exceeds the
coordinate/confidence gates against PyTorch. MLX does not guarantee
native-identical predictions. Preserve the PyTorch path when matching its
coordinates is essential; see the audit report for the measured limits.

Float16 uses faster GEMMs and rescales triangle contractions to protect their
range. It changes intermediate precision and is an explicitly approximate
mode. In the initial standard-checkpoint benchmark, a GFP seed moved about
1 Å relative to PyTorch; validate it on your own proteins before relying on
the larger speedup. Float32 with the process setting above is the default.
The ESMC backbone and diffusion network stay in PyTorch with their existing
precision policy; this feature does not quantize the backbone, change sampling
steps, or stop recycling early.

## Fallback and checkpoint behavior

- Registered PyTorch modules and parameters remain authoritative. State-dict
  keys, save/load methods, and gradient paths are preserved. Trunk-level hooks
  still run; accelerated execution bypasses hooks on its internal blocks.
  Disable the backend when instrumenting those internal modules.
- Compiled functions and derived MLX weights live in a weak cache outside the
  module state. Weight-version changes invalidate them. Checkpoint loads,
  device moves, disabling the backend, and deletion of the owning module
  release the cached weights. Copies reconstruct their own caches.
- Training, autograd-enabled calls, MPS autocast, torch.compile, CPU/CUDA inputs, distributed
  pair-row layouts, unsupported shapes/dtypes, missing MLX, and MLX runtime
  failures use PyTorch. Nonfinite MLX trunk output also falls back to the
  original float32 weights.
- MLX trunks are unchunked. A call must satisfy both L <= max_tokens and
  B * L² <= max_tokens². Larger calls retain the native chunk-size setting.
  Increasing this limit increases peak memory and needs separate validation.
- Native input preparation, MSAs and molecule typing are retained. Validation
  so far covers protein monomers, a two-chain protein input, and small batched
  folding tests; experimental checkpoints, real MSAs and non-protein inputs
  have not received equivalent pretrained numerical validation.

Successful dispatch can be inspected without inferring it from timings:

~~~python
from esm.models.esmfold2.mlx_backend import stats

print(stats(model))  # per-module trunk_calls, pool_calls, fallbacks, last_fallback
~~~

## Compact pooling and transfers

With atom_pooling=True, atom encoders fuse ReLU and mean aggregation in a
Metal kernel. A per-fold compact index/offset map handles arbitrary atom
ordering, masked padding, empty tokens, and multiple batches/samples without
creating a dense token-by-atom matrix. Valid NaNs remain NaNs; masked atoms
are excluded. Per-fold inference-cache metadata assumes feature tensors are
immutable for that fold, matching the existing inference-cache contract.

The native PyTorch sampler already has scatter-based pooling. Framework
handoffs made the MLX pooling option slower in the initial end-to-end tests,
so native pooling remains the default. The compact kernel is available for
larger workloads and a future MLX diffusion implementation.

Large MLX/PyTorch tensor transfers use Metal DLPack, retaining the producer's
buffer owner and synchronizing the producer before reading it. No NumPy
staging buffer is used. Ordinary MPS buffers on current PyTorch can be shared;
older/private buffers may require an MLX-managed copy. CPU metadata for
pooling is O(atoms + tokens) and is cached per fold.

## Validation and benchmarks

The focused GPU checks include masked/batched trunks, pooling edge cases,
noncontiguous DLPack views and lifetimes, cache invalidation, device moves,
deepcopy, overflow fallback, precision-policy fallback, and complete tiny
folding with multiple diffusion samples:

~~~sh
MLX_ENABLE_TF32=0 python -m pytest -o addopts='' \
  tests/models/esmfold2_mlx_test.py -q
~~~

The CPU contracts run without installing MLX; GPU cases skip when MPS is
unavailable. These inference checks do not establish experimental accuracy.

For a matched pretrained comparison:

~~~sh
MLX_ENABLE_TF32=0 python tools/benchmark_mlx.py \
  --checkpoint /path/to/ESMFold2 \
  --esmc-checkpoint /path/to/ESMC-6B \
  --ccd-cache /path/to/ccd_directory \
  --output /tmp/mlx-results.json
~~~

The benchmark compares native PyTorch, MLX trunks, and MLX trunks plus pooling,
at the same requested loops, steps, seeds, and backbone precision. It excludes
loading and first-call compilation, rotates mode order between timing rounds,
warms each configuration outside the timer, uses synchronized medians, records actual
dispatch counters, and exits unsuccessfully if its numerical agreement
limits are exceeded (defaults: aligned all-atom RMSD <= 0.1 Å and confidence
differences <= 0.02). Those are regression gates for the chosen panel, not a
general accuracy guarantee. See the
[implementation results](../../analysis/macos_mlx_implementation/REPORT.md)
for tested hardware, checkpoints, observed differences and remaining limitations.

`--profile` adds a separate stage profile with extra synchronization; it does
not enter the timed medians. To compare native PyTorch versions in isolated
environments with MLX disabled, use `tools/benchmark_torch_mps.py`.
The [PyTorch version comparison](../../analysis/macos_torch_versions/REPORT.md)
records the tested stable/nightly builds, timing changes and numerical limits.
The tool reports failed numerical gates and exits with status 1; passing a
latency check does not override numerical failures.
