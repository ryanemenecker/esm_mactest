# GFP layer audit and selective precision

**Historical experiment, reverted December 1, 2026 at the user's request.**
The active backend no longer accepts `dtype="mixed"`; float32 MLX and the
PyTorch fallback are retained. Measurements below are unchanged. The
original and selective math are archived in this folder, and the layer-audit
scripts use those snapshots. Commands selecting mixed through the former
public API describe the historical run rather than a current capability.

November 30, 2026. The layer comparison and targeted changes are implemented.
They reduce feature-level error, but **the expanded end-to-end numerical
gates still fail for GFP**. The remaining extra speed over float32 MLX is
small. Mixed precision remains experimental and opt-in.

## Identical-activation comparison

A native PyTorch fold of GFP (238 residues, seed 3) captured all ten trunk
inputs and outputs: four language-model conditioner calls, four main trunk
calls, the coda, and the confidence trunk. Each captured input was replayed
without changing its values. Native replay matched the captured output
**bit for bit in all ten cases** (maximum absolute difference 0).

Within each replay, outgoing/incoming triangle updates and transitions were
compared on the same native activation at that stage. A second comparison
evolved each MLX trajectory independently from the common captured trunk
input, measuring accumulated error after each block. Local errors therefore
do not inherit errors from preceding mixed layers; cumulative errors do.
Transition local errors measure the returned residual update, including its
float32 subtraction rounding floor. Feature RMS units below are not Å.

The audit finds distributed quantization error, not a single broken layer:

| Location (zero-based blocks, first call) | Original mixed RMS error | Float32 MLX RMS error |
| --- | ---: | ---: |
| Conditioner block 0, outgoing update | 0.00025 | 0.0000002 |
| Conditioner block 0, transition update | 0.03386 | 0.00001983 |
| Conditioner block 3, cumulative output | 0.06014 | 0.00004581 |
| Main trunk block 0, cumulative output | 0.00244 | See raw audit |
| Main trunk block 20, cumulative output | 0.01808 | See raw audit |
| Main trunk block 40, cumulative output | 0.04551 | See raw audit |
| Main trunk block 47, transition update | 0.03178 | 0.00001684 |
| Main trunk block 47, cumulative output | 0.07106 | 0.00006743 |

Small differences start in the first conditioner block. Its first transition
is the first large absolute jump. Errors then accumulate through the main
stack; the final main transition is another large local contributor. The
conditioner and final main transitions have native update RMS near 110 and
107 respectively, explaining why modest relative rounding error produces
large absolute feature differences. Norms and residuals alone were already
float32 in the original mixed mode; that did not protect these GEMMs.

## Precision ablations and implementation

Twenty policies/controls were screened using the same captured main-trunk
inputs and matched seed-3 complete folds. Full float32 controls passed, with
captured-input trunk error comparable to the original float32 implementation.
Protecting helper trunks, only the last block, only transitions, only
triangles, or only contractions was insufficient. Lower feature RMS did not
monotonically improve the resulting coordinates.

Examples from the saved screens (each compared to that process's PyTorch):

| Policy | GFP RMSD | Max pLDDT difference | Gate |
| --- | ---: | ---: | --- |
| Small stacks float32; main original mixed | 0.62590 Å | 0.01615 | Fail |
| Main transitions float32; triangles half | 0.64964 Å | 0.01732 | Fail |
| Main triangles float32; transitions half | 0.23937 Å | 0.01912 | Fail |
| Main output projections float32 | 0.09165 Å | 0.02105 | Fail |
| Half only in first 16 transition input GEMMs | 0.23449 Å | 0.02367 | Fail |
| Half only in first 8 transition input GEMMs | 0.03171 Å | 0.01281 | Pass |
| Half only in first 4 transition input GEMMs | 0.06120 Å | 0.00557 | Pass |

The eight-input-GEMM candidate reduced first-call captured-input final trunk
RMS error from 0.07106 to 0.01064, approximately 6.7×, in its screen. Seed 3
was used for selection; other seeds were reserved for subsequent validation.
The single-seed pass was not accepted as general agreement.

The production `dtype="mixed"` policy now:

- Uses half operands/output only for transition input GEMMs in the leading
  sixth of the main trunk, capped at eight blocks (blocks 0–7 of the standard
  48-block model). Stacks shorter than six use no half GEMMs.
- Keeps triangle projections/contractions/gates, transition output GEMMs,
  later blocks, norms and residuals float32.
- Keeps conditioner, coda, confidence and other helper trunks in float32 MLX.
- Requires `MLX_ENABLE_TF32=0` before Python starts for its protected float32
  GEMMs. No process-wide setting is silently changed. See MLX's
  [numerical precision policy](https://ml-explore.github.io/mlx/build/html/usage/precision.html).
- Records `half_matmuls` in successful-call statistics; the benchmark verifies
  this count is nonzero for mixed execution. Protected helper counts are zero.
- Preserves native PyTorch parameters, checkpoints, cache invalidation and
  training/device/runtime/nonfinite fallbacks. The all-float16 option and
  float32 math functions retain their previous arithmetic.

This is a fixed conservative experiment, not an optimal allocation or a
universal error bound. The original mixed code is archived in
[original_trunk.py](original_trunk.py) for reproducible comparisons.

The integrated implementation was replayed against the same captured inputs:

| Main trunk call | Original mixed final RMS error | Selective final RMS error | Float32 MLX final RMS error |
| --- | ---: | ---: | ---: |
| 0 | 0.07106 | 0.01064 | 0.00006743 |
| 1 | 0.06335 | 0.00724 | 0.00006655 |
| 2 | 0.07961 | 0.00706 | 0.00006386 |
| 3 | 0.06350 | 0.00822 | 0.00006360 |

This is a 6.7–11.3× reduction in accumulated feature RMS error, while still
substantially above float32 MLX. The protected conditioner block-0 transition
and main block-47 transition now match the float32 local-error floor. All
ten native replays still match their captured outputs exactly.

![Cumulative relative feature error on the captured GFP main-trunk input](per_layer.png)

The selective curve flattens after half GEMMs stop, but later float32 blocks
do not erase the inherited error. The final block can amplify it even though
that block itself uses full precision. This is distinct from the local
comparison on native input, where its selective error matches float32.

## Expanded end-to-end validation

Apple M5 Max, 128 GiB, macOS 26.6.2, Python 3.12.16, PyTorch 2.15.0,
MLX/MLX-Metal 0.32.3. Checkpoints are the same native standard ESMFold2 and
float32 ESMC-6B snapshots used in the earlier reports; IDs and settings are in
the [capture manifest](capture_manifest.json).

The expanded panel uses ubiquitin, GFP and the arbitrary two-chain protein
input, each with seeds 0–7: 24 input/seed pairs per backend. Requested loops
remain 3, sampling steps 20, samples 1 and language-model dropout 0. All
backbone/diffusion computation and atom pooling remain native PyTorch float32.
Both PyTorch and the current float32 MLX baseline are preserved as references.

The existing limits remain all-atom aligned RMSD <= 0.1 Å and absolute
confidence difference <= 0.02 on the returned 0–1 scale. **They were not
relaxed.** Every tested coordinate array was finite.

Across the 24 pairs, float32 MLX passes 23 against PyTorch. Selective mixed
passes 21 against PyTorch and 22 against float32 MLX. Ubiquitin and the
two-chain input pass all eight seeds against both references. The only
failures are GFP, detailed below.

GFP results reveal a baseline limit as well as remaining mixed error:

| Seed | Float32 MLX vs PyTorch RMSD | Selective vs PyTorch RMSD |
| --- | ---: | ---: |
| 0 | 0.00628 Å | 0.00741 Å |
| 1 | 0.01110 Å | **0.46928 Å** |
| 2 | 0.00509 Å | 0.01643 Å |
| 3 | 0.01908 Å | **0.22771 Å** |
| 4 | 0.01142 Å | 0.02020 Å |
| 5 | 0.00455 Å | 0.03258 Å |
| 6 | **0.46431 Å** | **0.51329 Å** |
| 7 | 0.00973 Å | 0.03004 Å |

Float32 MLX seed 6 also exceeds the confidence gate (maximum pLDDT difference
0.03207). Selective mixed exceeds that gate on seeds 1 and 6, with maximum
pLDDT difference 0.04290. Against float32 MLX, selective mixed has maximum
RMSD 0.46540 Å and maximum pLDDT difference 0.02048.

The baseline failure cannot explain away selective mode's failures on seeds
1 and 3, where float32 MLX passes. Conversely, no output can be within 0.1 Å
of both seed-6 references when those references themselves differ by 0.464 Å.
The reference failure must be reported separately, rather than attributing
all disagreement to half precision or changing the baseline silently.

Small feature differences accompany much larger coordinate differences on
some seeded trajectories. The layer audit alone does not isolate the exact
downstream amplification mechanism. Seeded execution is not a guarantee of
cross-framework prediction identity. Nor does any of this establish which
prediction is experimentally more accurate.

## Speed

Timings are synchronized medians of five folds after untimed warmup, with
mode order rotated between rounds. Loading, derived-weight construction and
compilation are excluded. Numerical runs and separately instrumented profiles
do not enter the medians.

| Input | PyTorch | Float32 MLX | Selective mixed |
| --- | ---: | ---: | ---: |
| Ubiquitin, 76 tokens | 0.916 s | 0.805 s | 0.789 s |
| GFP, 238 tokens | 8.304 s | 5.899 s | 5.788 s |
| Two chains, 136 tokens | 2.557 s | 2.107 s | 2.082 s |

The extra observed gain over float32 MLX is 1.2–2.0%, within the scale of
run-to-run timing variation. Relative to PyTorch, selective mixed is
1.16–1.43× faster. All nine timing series pass the spread check; the largest
max/min ratio is 1.094. Most of the earlier all-half
speed gain has been surrendered to protect precision. This is not evidence
of a compelling, numerically equivalent end-to-end improvement.

PyTorch remains the overall default and fallback; float32 remains the
default when opting into MLX. Mixed stays explicit and experimental. Neither
MLX mode should be described as native-identical across this expanded panel.
When matching native coordinates is essential, retain PyTorch.

## Implementation checks

- **403 CPU model/compatibility/packaging tests passed**, with existing
  expected failures/deselections and unavailable-device skips, under the
  base PyTorch 2.11 environment.
- **29 focused checks passed** under PyTorch 2.15 with Apple GPU access:
  21 MPS executions and 8 CPU contracts. They cover selected/protected weight
  dtypes, actual half-GEMM counters, masked batches, unchanged inputs,
  cache invalidation after half-weight updates, checkpoint/device/deepcopy
  behavior, large float32 residuals, missing precision policy, overflow
  fallback, DLPack lifetimes, pooling and a complete two-sample tiny fold.
- Ruff checks/formatting, targeted ty checks, and `git diff --check` passed.
  Whole-project clean typing is not claimed; the earlier implementation
  report documents the pre-existing environment-dependent diagnostics.
- The benchmark's status-1 exit is the expected **failed pretrained numerical
  gate**, not a failed unit suite or an accelerator runtime crash. No
  accelerator fallbacks occurred in the matched comparison.

## Data and reproduction

- [Original layer audit](layer_audit_original.json): native replay, local and
  cumulative errors for all 214 block executions / 856 stage rows.
- [Integrated selective audit](layer_audit_selective.json),
  [flat per-layer CSV](per_layer.csv), and [error plot](per_layer.png).
- [Operation ablations](ablation_operations.json),
  [projection ablations](ablation_projections.json),
  [protected-tail ranges](ablation_tail_ranges.json), and
  [float32 control / narrow-prefix policies](ablation_control_and_prefix.json).
- [Expanded matched comparison](comparison.json): all 24 pairs, individual
  timings, actual half-GEMM counters and separate reference agreement flags.
  The per-reference flags were added after the run using the same unchanged
  thresholds; no measured values or combined pass/fail results were changed.
- The 1.16 GB native activation artifact is kept locally, outside the repo.
  The manifest records its hash. It can be regenerated with the capture
  command below; only load trusted activation files.

```sh
MLX_ENABLE_TF32=0 python analysis/macos_mlx_precision/compare_layers.py capture \
  --checkpoint /path/to/ESMFold2 --esmc-checkpoint /path/to/ESMC-6B \
  --ccd-cache /path/to/ccd_directory --seed 3 \
  --activations /tmp/gfp-native.pt

MLX_ENABLE_TF32=0 python analysis/macos_mlx_precision/compare_layers.py audit \
  --checkpoint /path/to/ESMFold2 --activations /tmp/gfp-native.pt \
  --output /tmp/gfp-layer-audit.json

python analysis/macos_mlx_precision/summarize.py \
  --audit /tmp/gfp-layer-audit.json --output-dir /tmp/gfp-audit-summary

MLX_ENABLE_TF32=0 python tools/benchmark_mlx.py \
  --checkpoint /path/to/ESMFold2 --esmc-checkpoint /path/to/ESMC-6B \
  --ccd-cache /path/to/ccd_directory --compare-precisions --profile \
  --seeds 0 1 2 3 4 5 6 7 --repeats 5 --output /tmp/precision-comparison.json
```

The benchmark exits with status 1 for failed numerical gates. Separate
per-reference pass/fail fields distinguish baseline disagreement from mixed
disagreement. Passing unit tests is not a substitute for these pretrained
numerical results. Real MSAs, non-proteins, long sequences, experimental
checkpoints and other Apple generations have not received equivalent
validation.
