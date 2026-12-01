# Optional MLX backend: implementation and validation

November 30, 2026. Based on esm 3.5.0, commit
d49ee4606ea4a95a8bc7388171a6e21fefdf1c26; implementation changes are uncommitted.

Subsequent mixed-precision experiments were reverted December 1, 2026;
their [results](../macos_mlx_mixed/REPORT.md) and
[layer audit](../macos_mlx_precision/REPORT.md) remain archived. The active
backend retains float32 inference, and the measurements below describe that
original implementation.

The optional backend is implemented in
[esm/models/esmfold2/mlx_backend](../../esm/models/esmfold2/mlx_backend/).
See the [usage guide](../../cookbook/local/macos_mlx.md).

## Implemented behavior

- The standard and experimental models expose set_mlx_backend(). The default
  is off. Enabling it uses float32 MLX trunk stacks; float16 is an explicit
  approximate option.
- Native registered modules, parameters, state-dict keys and save/load paths
  remain intact. Trunk-level hooks still run; hooks inside the compiled trunk
  are bypassed, so disable acceleration to instrument internal blocks.
  Derived weights/functions live in a weak cache outside module state.
  Weight-version changes, checkpoint loads, device moves and disabling the
  backend invalidate that cache.
- Training, autograd, MPS autocast, torch.compile, other devices, distributed
  row layouts and unsupported calls retain PyTorch. Runtime failures and
  nonfinite MLX trunk results fall back with a warning.
- MLX's process-wide reduced-precision matmul policy is not silently changed.
  Float32 dispatch requires MLX_ENABLE_TF32=0 before starting Python, otherwise
  it warns and uses PyTorch. The initial unchunked budget is L <= 512 and
  B * L² <= 512²; larger calls retain native chunking.
- Synchronized Metal DLPack transfers replace large NumPy staging buffers.
  Strides and buffer ownership are preserved. The backend explicitly executes
  on the GPU even if the caller's current MLX stream is a CPU stream.
- Optional compact Metal atom pooling fuses ReLU and mean reduction using
  O(atoms + tokens) metadata. It handles unsorted indices, missing tokens,
  masked padding, batched samples, and NaNs consistently with the reference.
  Its per-fold metadata cache follows the existing immutable-feature contract.
- Compact pooling is separately configurable and off by default: the current
  PyTorch sampler's scatter reduction was faster end to end than crossing
  frameworks for this operation.
- Optional dependencies and license material are included in the built wheel.
  Base CPU/Linux installations do not require MLX. The CUDA-only kernel test
  module no longer imports Triton during collection on a Mac without CUDA.

The compiled trunk adapts the MIT-licensed contraction/rescaling approach
reviewed in esmfold2-mlx. Its license and attribution are included in the
package and THIRD_PARTY_NOTICE.md. This implementation does not depend on
installing that external repository.

## Checks

- CPU model/compatibility/packaging regression: **403 passed**, with existing
  skips, deselections and expected failures.
- Focused optional-backend suite on the Apple GPU: **22 passed**, comprising
  **14 real MPS test executions and 8 CPU contracts**. This includes strict
  float32 tensor agreement (2e-5 absolute/relative tolerance), float16 agreement,
  masked batches, overflow fallback, autocast fallback, missing-runtime
  fallback, weight updates, checkpoint loads, device moves, deepcopy, DLPack
  sharing/strides/lifetimes, pooling edge cases, and complete tiny folding with
  two diffusion samples.
- Ruff checks/formatting and touched-code ty 0.0.49 checks passed.
- A wheel was built and inspected: backend modules, the adaptation's MIT
  license and the optional-dependency metadata are included.
- Production-wide typing in the available dependency environment reports
  **32 diagnostics**, the same count as an unmodified HEAD checkout tested
  in that environment. These include existing NumPy typing and missing DockQ
  issues. No global clean typing claim is made. Touched production files and
  the benchmark tool pass their targeted check.

## Matched pretrained validation

Hardware/software: Apple M5 Max, 128 GiB unified memory, macOS 26.6.2,
Python 3.12.16, PyTorch 2.15.0, MLX/MLX-Metal 0.32.3.

Cached native checkpoints:

- ESMFold2: 8fc3ff471022fdce52c77030685eb775de0c00a3.
- ESMC-6B: 45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a.

This is the standard 48-block model. ESMC and diffusion stay in float32
PyTorch. Both paths use the same requested 3 loops, 20 sampling steps, one
sample, seeds 0 and 1, and lm_dropout=0.0. No reduced-step or adaptive-loop
speedup is included. Full folds include native featurization and decoding.

The final benchmark's numerical gates passed for every input/seed and both
MLX configurations: aligned all-atom RMSD <= 0.1 Å and maximum absolute
confidence difference <= 0.02 on the returned 0–1 scale. Observed maxima:

| Metric | Maximum over MLX configurations and seeds |
| --- | ---: |
| Aligned all-atom RMSD | 0.03266 Å |
| Per-atom pLDDT difference | 0.01555 |
| pTM difference | 0.000104 |
| ipTM difference | 0.0000537 |

All coordinates were finite and successful dispatch counters confirmed that
the accelerator paths actually ran. This establishes computational agreement
on the tested panel, not experimental accuracy. The two-chain input is an
arbitrary paired test input, not an experimentally validated interaction.
Real MSAs, non-protein inputs, experimental checkpoints, long proteins and
gradient-based design have not received equivalent pretrained validation.

## Speed and variability

The benchmark excludes loading and compilation and uses the median of three
synchronized folds after warm-up. The final run produced:

| Input | PyTorch | MLX float32 trunks | Trunks + compact pooling | Trunk speedup |
| --- | ---: | ---: | ---: | ---: |
| Ubiquitin, 76 tokens | 1.070 s | 0.842 s | 0.857 s | 1.27× |
| GFP, 238 tokens | 20.049 s* | 6.208 s | 6.460 s | Timing unstable* |
| Two chains, 136 tokens | 2.822 s | 2.238 s | 2.655 s | 1.26× |

*GFP's three baseline times were 24.572, 20.049 and 8.959 seconds. The raw
median would imply 3.23×, but that spread makes it an unsuitable headline
speedup. An earlier matched run gave 8.124 to 5.630 seconds (1.44×). That
earlier run also gave 1.16× and 1.23× for ubiquitin and the two-chain input.
Use approximately **1.2–1.3× on the stable short/two-chain cases** as the
conservative result. More repeated/interleaved measurements on an idle
machine are appropriate before generalizing latency. The benchmark now flags
a timing spread above 20%.

The final pooling timings were slower than trunk-only execution, and some
pooling measurements also varied substantially. Native pooling is therefore
the default. Compact pooling is an available primitive for future MLX
sampling and further workload-specific testing, rather than a claimed
whole-model speedup in this configuration.

The exploratory float16 run gave larger speedups, including 8.654 to 3.409
seconds for GFP. However, one GFP seed differed by **1.015 Å**, with maximum
pLDDT difference 0.0347. It fails the float32 numerical regression limits and
is not advertised as equivalent. This measurement drove the conservative
default precision choice.

Separate stage profiles are instrumented folds with additional barriers.
They should not be substituted for the uninstrumented medians. The GFP
profile attributed roughly two-thirds of its instrumented runtime to the
main float32 trunk, versus about 7% to diffusion. The ubiquitin profile was
an outlier and is not used for a precise stage breakdown.

## Next areas worth testing

1. **A mixed-precision trunk with float32 residuals and normalization.**
   The current float16 mode narrows the residual stream across 48 blocks.
   Test retaining that stream and normalization in float32 while using
   float16 GEMMs. The goal is to recover some of the faster mode's throughput
   while reducing its observed drift; accuracy gains are a hypothesis to
   validate, not an established result.
2. **Keep more of the recycling/sampling path in one framework.** Moving the
   recurrence and diffusion network to MLX would reduce queue handoffs and
   allow compact pooling to stay within an MLX graph. Keep sampling settings
   and PyTorch noise/dropout draws matched initially.
3. **Alternatively, dispatch compact pooling on PyTorch's own MPS queue.**
   [torch.mps.compile_shader](https://docs.pytorch.org/docs/main/generated/torch.mps.compile_shader.html)
   provides a route to a native Metal reduction without cross-framework
   barriers when the sampler remains PyTorch. This was identified, not
   implemented or benchmarked here.
4. **Tile MLX contractions for larger pair grids.** Inputs above the initial
   pair-memory budget fall back safely, but get no MLX trunk speedup. Add
   bounded-memory tiling and validate masks, batches, range and numerical
   agreement over substantially longer sequences.
5. **Reduce backbone memory and repeated work.** Layer-wise checkpoint loading,
   optional quantized ESMC, streaming its projected hidden-state contribution
   instead of retaining all 81 states, and caching deterministic features
   across repeated seeds remain useful. The backbone still dominates this
   implementation's memory footprint.
6. **Expand accuracy and performance coverage.** Add matched native-model
   panels covering real MSAs, interfaces with DockQ/ipTM checks, non-protein
   inputs, multiple samples and multiple Apple generations. Default precision
   and sampling policies should follow those results.

## Reproduction and data

- [float32_validated.json](float32_validated.json): final gated run, dispatch
  counters, individual timings, scores and separate stage profiles.
- [float32_initial.json](float32_initial.json): earlier conservative-mode run.
- [float16_exploratory.json](float16_exploratory.json): faster approximate mode,
  including the GFP disagreement that failed the conservative regression gate.
- [metadata.json](metadata.json): environment, snapshots and check counts.

Run tools/benchmark_mlx.py as documented in the usage guide. For strict
float32, set MLX_ENABLE_TF32=0 before Python starts. The tool saves numerical
pass/fail results and refuses to label an all-PyTorch fallback as an MLX run.
