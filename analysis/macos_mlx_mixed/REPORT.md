# Mixed-precision MLX trunk

**Historical experiment: mixed precision was reverted December 1, 2026.**
The active public API rejects `dtype="mixed"`. The numerical probe uses
archived math for reproduction; the measured results below are preserved.

November 30, 2026. Extends the [optional MLX implementation](../macos_mlx_implementation/REPORT.md).

Historical report: the initial all-half-GEMM mixed mode below has been
replaced by a more selective precision policy. See the
[subsequent layer audit and validation](../macos_mlx_precision/REPORT.md).

The requested mode is implemented as `model.set_mlx_backend(dtype="mixed")`.
It is faster on the tested Apple GPU, but it does **not** pass the existing
0.1 Å coordinate regression gate for every tested protein/seed. It remains
explicitly opt-in; the default is still strict float32 MLX.

## Precision policy and compatibility

- The residual stream, each residual addition, LayerNorm inputs/parameters/
  computation, and sigmoid/SiLU gating stay in float32.
- Projection, triangle-contraction and transition GEMMs use float16 operands
  and outputs. Each GEMM output is converted to float32 before further
  pointwise computation or normalization. This does not claim float32 GEMM
  output precision.
- Triangle projections scale the first contraction operand by 1/256 to protect
  the half-output range. The following float32 normalization uses epsilon
  divided by 256², preserving the reference algebra before rounding.
- The native PyTorch parameters/checkpoint format remain unchanged; half
  weights are derived into the existing inference cache. Disabling or
  reconfiguring the backend invalidates that cache.
- Existing training/autograd/autocast/device/shape/runtime fallbacks remain
  available. A nonfinite mixed result falls back to native float32 PyTorch.
  Finite numerical drift cannot be detected by that guard.
- The existing float32 and all-float16 paths retain their previous arithmetic.
  Pooling, backbone precision, diffusion, loop counts, and sampling policy
  are unchanged by selecting mixed precision.

See the [usage guide](../../cookbook/local/macos_mlx.md).

## Matched pretrained benchmark

Apple M5 Max, 128 GiB unified memory, macOS 26.6.2, Python 3.12.16,
PyTorch 2.15.0, MLX/MLX-Metal 0.32.3. Strict baseline execution used
`MLX_ENABLE_TF32=0` before starting Python.

Native cached checkpoints:

- ESMFold2: `8fc3ff471022fdce52c77030685eb775de0c00a3`.
- ESMC-6B: `45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a`.

All modes use the same standard checkpoint, float32 ESMC/diffusion, native
atom pooling, requested 3 loops and 20 sampling steps, one diffusion sample,
and `lm_dropout=0.0`. Numerical comparisons cover seeds 0, 1, 2 and 3 for
each of three inputs: 12 matched input/seed pairs per mode. The arbitrary
two-chain input is not a validated biological interaction.

Timing uses the median of three synchronized folds with seed 0, excluding
loading, derived-weight construction and compilation. The mode order rotates
between rounds, with an untimed warmup after every reconfiguration. All nine
timing series had max/min spread below 1.12, within the tool's 1.2 limit.
These are whole-fold times, including native featurization and decoding.

| Input | PyTorch | Float32 MLX | Mixed MLX | Mixed speedup over PyTorch | Mixed speedup over float32 MLX |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ubiquitin, 76 tokens | 0.902 s | 0.785 s | 0.637 s | 1.42× | 1.23× |
| GFP, 238 tokens | 8.238 s | 5.795 s | 4.291 s | 1.92× | 1.35× |
| Two chains, 136 tokens | 2.570 s | 2.107 s | 1.522 s | 1.69× | 1.38× |

Dispatch counters confirm both MLX modes actually ran every configured trunk
stack, with no runtime fallbacks in these measurements.

Separate stage profiles, which add synchronization and do not enter these
medians, put GFP's main trunk at 3.830 s in float32 MLX versus 2.556 s in mixed
mode. They support the intended source of the improvement; they are not
standalone kernel benchmarks.

## Numerical agreement: a remaining limit

The pre-existing regression gates are aligned all-atom RMSD <= 0.1 Å and
maximum absolute confidence difference <= 0.02 on the returned 0–1 scale.
Coordinates must also be finite. Both references are compared directly;
agreement with float32 MLX is not inferred from agreement with PyTorch.

Maximum differences across the four seeds for each input:

| Input | Mixed vs PyTorch RMSD | Mixed vs float32 MLX RMSD | Mixed vs PyTorch pLDDT difference | Mixed gate |
| --- | ---: | ---: | ---: | --- |
| Ubiquitin | 0.00952 Å | 0.00720 Å | 0.01035 | Pass |
| GFP | 0.63495 Å | 0.62677 Å | 0.01791 | **Fail** |
| Two chains | 0.06616 Å | 0.06708 Å | 0.01827 | Pass |

GFP's mixed-vs-PyTorch RMSDs for seeds 0–3 were 0.10710, 0.07614, 0.07520
and 0.63495 Å. Thus two GFP seeds fail the coordinate threshold. Confidence
differences pass across the panel: maximum mixed-vs-PyTorch differences are
0.01827 pLDDT, 0.003370 pTM and 0.0001354 ipTM; maxima versus float32 MLX are
0.01837, 0.003377 and 0.0001903 respectively. All coordinates were finite.

The float32 MLX baseline passes all 12 matched input/seed pairs, with maximum
RMSD 0.01811 Å and maximum pLDDT difference 0.01566 versus PyTorch.

The benchmark intentionally exits with status 1 because the mixed GFP gate
fails. This is a numerical validation result, not a runtime failure. The
policy was not relaxed to obtain a passing result.

### Output-precision diagnostic

A separate process repeated GFP seed 3 and tested an unshipped variant that
rounds operands to half, then computes GEMMs in strict float32 without
half-output rounding. This is a numerical probe, **not** a float16-GEMM
implementation or a speed candidate. The ordinary production mixed mode
differed by 0.77888 Å from that process's PyTorch reference; the diagnostic
variant differed by 16.247 Å. Float32 MLX differed by 0.00914 Å.

This single trajectory does not establish output rounding as the dominant
cause or show that retaining GEMM outputs in float32 will solve agreement.
It also shows that seeded end-to-end drift depends on the execution context;
0.635 Å from the main panel should not be treated as a guaranteed bound.
The diagnostic's process-local monkey patches are restored and are not part
of the production backend. Its helper dispatch was explicitly confirmed.

The sensible next step is a per-layer error audit on identical captured
activations, including projection operand rounding, contraction scaling,
and conditioning stacks, before choosing a more selective precision policy
or writing a new GEMM kernel. The present implementation is a useful faster
option for workload-specific testing, not a numerically equivalent default.

These comparisons establish computational differences on a small panel;
they do not establish experimental structure accuracy. Real MSAs, non-protein
inputs, longer sequences, experimental checkpoints and other Apple chips
have not received equivalent pretrained mixed-precision validation.

## Checks and reproduction

- **403 CPU model/compatibility/packaging tests passed** under the base
  PyTorch 2.11 environment, with existing expected failures/deselections and
  unavailable-device skips.
- **26 focused checks passed** with PyTorch 2.15 and real Apple GPU access:
  18 MPS executions and 8 CPU contracts. Added coverage checks masked/batched
  mixed trunks, float32 normalization, residual values outside half range,
  nonfinite mixed fallback, and a complete tiny fold with two samples.
- Ruff checks/formatting and targeted ty checks passed for the touched
  production files, benchmark, and diagnostic script.

For the matched comparison:

```sh
MLX_ENABLE_TF32=0 python tools/benchmark_mlx.py \
  --checkpoint /path/to/ESMFold2 \
  --esmc-checkpoint /path/to/ESMC-6B \
  --ccd-cache /path/to/ccd_directory \
  --compare-precisions --profile --seeds 0 1 2 3 --repeats 3 \
  --output /tmp/mlx-precision-results.json
```

The [full raw comparison](comparison.json) includes settings, individual
timings, both numerical references, counters, profiles and the failed gate.
The [separate diagnostic](rounding_diagnostic.json) can be reproduced with
[diagnose_output_rounding.py](diagnose_output_rounding.py), using the same
checkpoint/CCD options, `--seed 3`, and `--output /tmp/rounding.json`.
