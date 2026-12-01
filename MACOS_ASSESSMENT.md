# macOS feasibility assessment

Subsequent implementation: see the [optional MLX backend guide](cookbook/local/macos_mlx.md)
and [validation results](analysis/macos_mlx_implementation/REPORT.md).
This assessment records the original unchanged PyTorch baseline.

Assessed on November 30, 2026, at commit
`d49ee4606ea4a95a8bc7388171a6e21fefdf1c26` (package version 3.5.0).

Follow-up: [MLX performance review and additional optimization experiments](MACOS_MLX_REVIEW.md).
That review demonstrates faster inference by replacing selected trunk stacks;
this initial assessment describes the unchanged PyTorch execution baseline.

**Verdict: local inference on Apple Silicon is feasible, and substantial parts
already work without source changes.** A complete pretrained ESMFold2 model,
including its ESMC-6B backbone, completed a short folding smoke test on the Apple
GPU with PyTorch 2.15.0 and an explicitly float32 backbone. Making this a
maintained macOS target requires dependency guidance, device and precision
handling, and MPS integration tests. Reproducing the CUDA performance
optimizations would be a separate, substantially larger project.

No model implementation or package configuration was changed during this
assessment. Test environments and diagnostic scripts were created under `/tmp`;
existing cached weights were used without downloading checkpoints.

## Existing portability

- `pyproject.toml:85` already includes `osx-arm64` in the Pixi workspace.
  `pixi.lock` contains native Apple Silicon PyTorch wheels, including 2.11.0.
- `pyproject.toml:55` restricts Triton to Linux x86-64. Flash Attention,
  `opt-core`, and CUDA bindings in the Pixi configuration are Linux-specific.
- `esm/models/esmfold2/layers.py:34` skips Triton kernel imports when CUDA is
  unavailable. The model retains reference PyTorch implementations.
- `esm/models/esmc/layers.py:368` gates Flash Attention on CUDA tensors and
  otherwise uses PyTorch scaled dot-product attention.
- There is no mandatory repository-owned CUDA/C++ extension build to translate
  before the reference path can run.

These decisions make PyTorch's existing
[MPS backend](https://docs.pytorch.org/docs/2.11/notes/mps.html) the natural route.
An MLX rewrite is unnecessary for initial support.

## Verification performed

Host: macOS 26.6.2, arm64. Python 3.12.16. Isolated temporary environments
inherited installed runtime dependencies, including Transformers 5.23.0,
Biotite 1.8.0, RDKit 2026.9.2, Accelerate 1.16.0, and Einops 0.8.2.
PyTorch 2.11.0 and 2.15.0 were tested separately. This was not a clean-room
installation test of every locked dependency.

| Check | PyTorch 2.11.0 | PyTorch 2.15.0 |
| --- | --- | --- |
| ESMC and ESMFold2 imports without CUDA | Pass | Pass |
| Selected existing CPU tests | 170 passed | 170 passed |
| Tiny ESMC on MPS, float32 and bfloat16 | Pass | Pass |
| Tiny ESMC with an attached SAE and sparse output on MPS | Pass | Pass |
| Pretrained ESMC-300M, float32 CPU/MPS comparison | Pass | Pass |
| Tiny ESMFold2 trunk, diffusion sampler, and confidence heads on MPS | Pass | Pass |
| Tiny ESMFold2 with real input preparation and mmCIF export on MPS | Pass | Not repeated after diagnostic script correction |
| ESMC FP8 weight fallback on MPS | Fails: unsupported FP8 dtype | Pass on tiny model; CUDA FP8 GEMM path remains disabled |
| Full pretrained ESMFold2 + ESMC-6B on MPS, float32 | Fails at int64 reduction | Pass |

For ESMC-300M, a padded batch containing a 76-residue ubiquitin sequence and a
three-residue sequence produced finite logits on CPU and MPS. Maximum absolute
logit differences were approximately `1.98e-4` with PyTorch 2.11 and `1.53e-4`
with 2.15. This is a small numerical comparison, not a downstream accuracy
benchmark. Pretrained ESMC-600M and standalone ESMC-6B were not separately
benchmarked; ESMC-6B was exercised within the successful folding run.

The full folding smoke test used cached snapshots:

- ESMFold2: `8fc3ff471022fdce52c77030685eb775de0c00a3`.
- ESMC-6B: `45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a`.

It used a 76-residue ubiquitin sequence, one trunk loop, two diffusion steps,
one sample, `lm_dropout=0.0`, the reference kernel backend, and float32 model
weights. It produced an mmCIF file with 601 atoms and finite coordinates and
pLDDT values. `PYTORCH_ENABLE_MPS_FALLBACK` was unset.

**This establishes execution, not structural accuracy.** The deliberately
reduced sampling settings yielded low confidence (mean pLDDT approximately
0.20 on the returned 0–1 scale). Production sampling settings, long sequences,
complexes, ligands, MSAs, experimental checkpoints, training, and binder-design
optimization were not validated on MPS.

The selected CPU regression command, run once per PyTorch version, was:

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python -m pytest \
  -o addopts='' -m 'not gpu and not manual' \
  tests/models/esmc_test.py \
  tests/models/esmfold2_cpu_only_test.py \
  tests/models/esmfold2_test.py \
  tests/models/esmfold2_sampler_test.py \
  tests/models/esmfold2_api_test.py \
  -q --disable-warnings --tb=short
```

Each run reported 170 passed and 42 deselected. These are the same 170 tests
on two versions, not 340 distinct tests or the complete repository test suite.

## Changes needed for dependable support

1. **Document a tested Mac dependency baseline.** The checked-in lock resolves
   PyTorch 2.11.0 on macOS, but that version fails in the full backbone input
   path. At `esm/models/esmfold2/layers.py:3308`, `scatter_reduce_` with int64
   values raises `RuntimeError: not supported for torch.int64` on MPS. The
   operation and complete smoke test work on 2.15.0. Either use 2.15 as the
   initial validated Mac baseline, or implement and test a narrow fallback
   for this metadata reduction. Intermediate versions were not tested, so
   2.15 is not established as the earliest working release. PyTorch 2.15
   [requires macOS 15 or newer for MPS](https://pytorch.org/blog/pytorch-2-15-release-blog/).
2. **Choose precision by backend.**
   `esm/models/esmfold2/model.py:939` defaults the backbone to FP8. This fails
   on MPS with 2.11. A float32 backbone is the verified complete-inference
   baseline. Although the tiny FP8 fallback works on 2.15, this repository's
   FP8 GEMM dispatcher is CUDA-only (`esm/models/esmfold2/fp8.py:34`), and the
   full model's FP8/bfloat16 path was not validated. Do not cast the entire
   folding model to bfloat16 as a presumed fix: reference-path float32
   features and weights need a coherent precision policy.
3. **Add MPS device selection and examples.** ESMC's automatic device choice
   selects CUDA or CPU (`esm/models/esmc/model.py:220`), and ESMFold2 defaults
   to CPU. Explicit `device="mps"` works for the tested configurations.
   ESM3 has a similar CUDA/CPU default; its pretrained inference was not tested.
4. **Harden device-specific contexts.** The backbone context at
   `esm/models/esmfold2/model.py:1178` names CUDA unconditionally. Other
   folding autocast regions only enable AMP on CUDA. These should become
   explicit backend policies before introducing mixed precision on MPS.
   Both seed helpers (`processor.py:24` and `layers.py:3234`) save CPU/CUDA
   RNG state but omit MPS state. A direct probe confirmed that the processor
   context does not restore MPS RNG state on exit. This does not mean that
   repeated seeded calls always differ: the tiny 2.11 run repeated exactly,
   while 2.15 showed small coordinate differences.
5. **Add Mac regression coverage.** Current CI in `.github/workflows/ci.yml`
   runs on Ubuntu. Add macOS import/CPU tests, plus actual MPS integration
   coverage where a GPU is available. Include a real backbone path: synthetic
   hidden states bypassed the int64 operation that failed in the full model.

PyTorch documents an optional
[CPU fallback environment variable](https://docs.pytorch.org/docs/2.15/mps_environment_variables.html)
for unsupported MPS operators. It should be an explicit diagnostic option;
it is not evidence that every dtype-specific failure is handled.

## Memory, performance, and scope

The full tested model contains approximately 6.58 billion parameters. After
the successful 76-residue run, PyTorch reported **26.54 GB of live MPS tensor
allocations** and **27.91 GB of driver allocations** (decimal GB). These are
end-of-run readings, not peak measurements or system-wide memory use. The
float32 baseline therefore exceeds a 16 or 24 GB machine's total memory;
32 GB leaves little room for the OS and additional intermediates. Longer
inputs increase pair-representation memory quadratically. Smaller ESMC models
are a much less demanding starting point.

Do not extrapolate CUDA throughput or long-context capacity to MPS. The
vendored Triton kernels, CUDA cubins, and Fold-CP/NCCL paths do not transfer
directly to Apple GPUs. The repository's distributed manager lists CUDA/NCCL
and CPU/Gloo, with no MPS backend. Upstream
[Triton lists Linux as its supported platform](https://github.com/triton-lang/triton#compatibility).
Metal-specific optimization should follow profiling of the working reference
path.

This assessment targets **Apple Silicon**. Intel Macs are a different and
less practical target for local inference: this repository requires
`torch>=2.11`, while official PyTorch macOS x86 builds were
[discontinued for release 2.3](https://dev-discuss.pytorch.org/t/pytorch-macos-x86-builds-deprecation-starting-january-2024/1690).
Network API client code is largely platform-independent, but the package's
local-inference dependencies still affect installation.

## Suggested initial configuration

Use native arm64 Python 3.12, PyTorch 2.15.0, and the package's normal macOS
dependencies. Retain float32 for the folding trunk and backbone initially:

```python
from esm.models.esmfold2 import EsmFold2Model

model = EsmFold2Model.from_pretrained(
    "biohub/ESMFold2",
    device="mps",
    esmc_precision="fp32",
).eval()
model.set_kernel_backend(None)
```

The successful assessment run used the two local checkpoint snapshots listed
above, loading the trunk with `load_esmc=False`, attaching the cached ESMC-6B
via `model.load_esmc(path, precision="fp32")`, and then moving the model to
MPS. The Hub example expresses the equivalent device and precision choices;
future published checkpoints still require validation.

Maintained ESMC support is a small hardening task. Dependable ESMFold2 support
is a bounded compatibility and validation project, with mixed precision and
memory optimization as follow-up work. CUDA feature/performance parity is a
separate undertaking.
