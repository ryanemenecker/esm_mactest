# Review of esmfold2-mlx and further Mac optimizations

Follow-up: the optional backend is now implemented. See the
[usage guide](cookbook/local/macos_mlx.md) and
[implementation validation](analysis/macos_mlx_implementation/REPORT.md).
The review below records the earlier investigation before that implementation.

Reviewed November 30, 2026. Local repository: `d49ee4606ea4a95a8bc7388171a6e21fefdf1c26`
(esm 3.5.0). External repository: [`593ef3e`](https://github.com/abhi0raj/esmfold2-mlx/tree/593ef3ee6a9cc12216a138550719567d8d6e1d72).

**Recommendation: adopt an optional MLX inference backend, beginning with the
folding trunks.** The speed gains are supported by both the implementation and
local measurements. Keep sampling reductions, quantization, and adaptive
recycling independently configurable and validated. There are worthwhile
improvements beyond this port, especially for longer proteins and repeated
inference.

Only assessment documents, diagnostic benchmarks, and results were added here.
Production model code and dependencies remain unchanged.

## What the port does

| Technique | Implementation | Implication |
| --- | --- | --- |
| Avoid strided PyTorch activation slices | [`fast_trunk.py`](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/src/esmfold2_mlx/fast_trunk.py) splits projection weights into contiguous pieces and disables chunking by default | Useful on the original M1/PyTorch combination; remeasure on newer systems |
| Compile the folding trunk in MLX | [`mlx_trunk.py`](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/src/esmfold2_mlx/mlx_trunk.py) expresses triangle contractions as batched matmuls | Replaces a major repeated compute stage |
| Use FP16 with range protection | The same module scales one triangle-contraction operand by 1/256 and the following normalization epsilon by 1/256² | Controls FP16 overflow while preserving the normalization's algebra; numerical validation remains necessary |
| Fuse memory operations in Metal | [`mlx_trunk_kernels.py`](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/src/esmfold2_mlx/mlx_trunk_kernels.py) combines gating/layout conversion, normalization/layout conversion, and residual/normalization operations | Reduces intermediate buffers and memory traffic |
| Move diffusion to MLX | [`mlx_diffusion16.py`](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/src/esmfold2_mlx/mlx_diffusion16.py) uses FP16 token/conditioning/pair operations with FP32 residuals, coordinates, and integration | Precision is selected per operation rather than casting the whole model |
| Stream and quantize ESMC | [`fast6b.py`](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/src/esmfold2_mlx/fast6b.py), [`mlx_esmc.py`](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/src/esmfold2_mlx/mlx_esmc.py), and [`memtrim.py`](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/src/esmfold2_mlx/memtrim.py) load layers incrementally, support grouped 8-bit weights, bound in-flight layers, and discard duplicate/cached weights | Large reduction in peak and idle memory; streaming and quantization are separate choices |
| Compile recycling across framework boundaries | [`var_6b_mlx_loop.py`](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/src/esmfold2_mlx/var_6b_mlx_loop.py) keeps recurrence and trunk operations in MLX while preserving PyTorch dropout draws | Avoids repeated handoffs of large pair tensors |
| Stop converged recycling early | [`var_6b_adaptive.py`](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/src/esmfold2_mlx/var_6b_adaptive.py) uses the 95th percentile of predicted-distance changes, with a 0.5 Å threshold | Saves actual model iterations and changes the inference procedure |

Their [published benchmark](https://github.com/abhi0raj/esmfold2-mlx/blob/593ef3ee6a9cc12216a138550719567d8d6e1d72/docs/benchmark.md)
reports 48.86 to 6.49 seconds for a 238-residue protein with ESMFold2-Fast on an
M1 Pro: 7.5×. That comparison uses 20 sampling steps on both sides and three
scheduled recycling loops, but the optimized stack can exit recycling early.
The 300M 9.1× comparison also changes sampling steps; its matched-50-step row
is 8.1×. These figures describe specific checkpoints, settings, software, and
hardware.

## What was measured locally

Apple M5 Max, 128 GiB unified memory, macOS 26.6.2, Python 3.12.16, PyTorch
2.15.0, MLX/MLX-Metal 0.32.3. Each main timing is the median of three runs
after a warm-up, with both frameworks synchronized. No GPU benchmarks ran
concurrently. Model loading and compilation are excluded.

The cached **standard ESMFold2 checkpoint with 48 trunk blocks** was used,
not the port's 24-block Fast checkpoint. This tests applicability to this
repository; it does not reproduce the published M1 Pro benchmark.

### Isolated pretrained trunk

Inputs were synthetic pair grids with the released trunk weights. Times
include the wrapper's framework handoffs.

| Variant | L=76 | L=146 | L=238 | Speedup at L=238 |
| --- | ---: | ---: | ---: | ---: |
| Current PyTorch, chunk size 64 | 0.121 s | 0.466 s | 1.472 s | 1.00× |
| Current PyTorch, unchunked | 0.117 s | 0.442 s | 1.493 s | 0.99× |
| Port's PyTorch weight-splitting patch, unchunked | 0.117 s | 0.438 s | 1.535 s | 0.96× |
| Explicit contiguous activation slices, unchunked | 0.131 s | 0.501 s | 1.751 s | 0.84× |
| Compiled MLX, FP32 storage/default compute | 0.050 s | 0.185 s | 0.616 s | 2.39× |
| Compiled MLX, FP16 | 0.031 s | 0.116 s | 0.359 s | 4.10× |
| Compiled MLX, FP16 plus Metal kernels | 0.029 s | 0.105 s | 0.348 s | 4.23× |

The old PyTorch layout workaround is not a useful default on this M5/PyTorch
combination. The MLX backend supplies the substantial gain. The additional
Metal fusion improved the FP16 trunk by about 3% at L=238, so further fusion
alone is unlikely to yield another large whole-fold speedup.

All outputs were finite. These synthetic-input tensor checks do not establish
structural accuracy. In particular, the MLX FP32-storage row uses the default
compute policy, which can be reduced precision on M5 hardware. MLX documents
this behavior and the [`MLX_ENABLE_TF32` setting](https://ml-explore.github.io/mlx/build/html/usage/precision.html).
A controlled block-by-block diagnostic with that setting disabled matched
PyTorch to approximately 2.35e-6 relative RMS after 48 blocks. A separate
exploratory compiled timing run under that setting had an inconsistent
synthetic-input comparison and was not used as a parity result. Precision
controls need explicit regression coverage before shipping a backend.

### Complete folding model, replacing only the trunk stacks

The same model and ESMC-6B weights were used on both sides. ESMC stayed in
float32 PyTorch. Only the main trunk, LM encoder trunk, coda trunk, and
confidence trunk were replaced by the port's FP16/Metal wrappers. Diffusion
remained PyTorch; quantization, adaptive stopping, and sampling reductions
between variants were absent.

Settings: ubiquitin, 76 residues, 3 loops, 20 diffusion steps, one sample,
`lm_dropout=0.0`. Seed 0 was timed; seed 1 received an additional comparison.

| Variant | Median fold time | Mean pLDDT, seed 0 | pTM, seed 0 |
| --- | ---: | ---: | ---: |
| Current PyTorch | 0.897 s | 0.80356 | 0.74392 |
| MLX FP16/Metal trunk stacks | 0.490 s | 0.80386 | 0.74426 |

This is a **1.83× whole-fold improvement from the trunks alone**. Aligned
all-atom RMSD versus the matched PyTorch fold was 0.0028 Å for seed 0 and
0.0047 Å for seed 1. Coordinates remained finite. This is numerical agreement
on one protein, not an experimental accuracy benchmark or evidence of parity
for longer sequences, interfaces, MSAs, or other molecule types.

## Further improvements worth making

### 1. Replace dense atom-to-token averaging in the MLX sampler

The port creates a dense one-hot matrix and uses an `[L, A] @ [A, C]` matmul
for atom pooling (`mlx_diffusion.py:361` and `mlx_diffusion16.py:153`). Only
one token owns each atom. A segmented mean can represent the mapping with
token offsets and counts instead of a quadratic dense matrix.

A small Metal prototype fused ReLU with this reduction. For eight atoms per
token and 768 channels:

| Tokens | Dense averaging | Compact Metal reduction | Operation speedup | Dense map avoided |
| --- | ---: | ---: | ---: | ---: |
| 238 | 0.381 ms | 0.215 ms | 1.77× | 1.81 MB |
| 1,000 | 1.845 ms | 0.240 ms | 7.68× | 32 MB |

These are medians of nine isolated operations, excluding construction of the
dense map. The prototype matched the NumPy reference exactly for these
inputs; the default MLX dense matmul differed by up to about 0.0011. Thus it
is not bit-identical to that reduced-precision dense calculation. Full-fold
validation is still required. The prototype assumes atoms are grouped by
token; validate that condition or retain a generic scatter fallback.

This is particularly useful for extending the MLX path to longer proteins.
The current PyTorch implementation already uses scatter/segment aggregation
(`esm/models/esmfold2/layers.py:1439`), so the improvement belongs in the MLX
sampler rather than replacing an existing dense operation in native PyTorch.

### 2. Remove remaining NumPy handoffs and synchronize at deliberate boundaries

The trunk already uses DLPack. The diffusion helper `_to_mx` and its final
outputs still pass through CPU tensors/NumPy (`mlx_diffusion.py:423–428`).
For a float32 `[1, 238, 238, 256]` tensor, a local conversion probe measured
1.849 ms through NumPy versus 0.0256 ms using synchronized DLPack with
`copy=False`. This is a transfer-only result, not a 72× whole-fold speedup.

Use the existing DLPack bridge consistently for large tensors, then profile
whether more of the loop can remain within one framework. Preserve producer
synchronization and buffer lifetimes. Official [MLX interop documentation](https://ml-explore.github.io/mlx/build/html/usage/numpy.html#pytorch)
explains that ordinary PyTorch 2.12+ MPS tensors can share storage; older/private
Metal buffers may require copying. The port's PyTorch 2.11 pin predates this
improvement. Do not blindly remove its synchronization calls.

### 3. Stream hidden states into the folding projection

The port streams ESMC weights but still saves and stacks all 81 float32 hidden
states (`mlx_esmc.py:170–176`, `memtrim.py:139–154`). This is approximately
`81 × L × 2560 × 4` bytes: **0.83 GB per 1,000 LM tokens**, before downstream
projection intermediates.

For folding, project and accumulate each layer's contribution as it becomes
available. Native `LanguageModelShim.token_state` applies a LayerNorm and
linear projection per layer before taking the learned weighted combination
(`esm/models/esmfold2/layers.py:3212`). Preserve that order, the final normalized
state, BOS/EOS handling, and modified-residue mappings. This can avoid holding
the full 81-layer stack. Retain the existing all-hidden-states API for callers
that actually request it. This proposal was derived from the code; a complete
implementation was not benchmarked.

### 4. Offer separate memory and throughput modes

Layer-by-layer loading is valuable regardless of available memory. Streaming
every layer from the converted file on every fold is a separate tradeoff.
`memtrim.py` currently drops resident ESMC layers and reopens the cache per
fold, while the default cleanup also clears allocator caches.

Keep those defaults as a low-memory option. On a 128 GiB Mac, test retaining
the quantized backbone and reusable buffers for repeated work. Choose the
streaming window and memory budget from available memory, sequence length,
and requested sample count. Compare cold-cache, warm-cache, and sustained
FASTA throughput rather than just warm isolated folds. Benefits are expected
but were not measured in this assessment.

### 5. Accelerate multiple samples and repeated seeds

The MLX diffusion dispatcher only serves batch size one, one diffusion sample,
and no requested atom intermediates (`var_mlx_diffusion16.py:19`). Other calls
fall back to PyTorch, potentially reloading diffusion weights previously
discarded by memory trimming.

Add bounded batched/tiled MLX sampling and amortize shared conditioning.
For repeated seeds of the same input, cache immutable features and deterministic
ESMC projections. Continue drawing per-loop dropout and diffusion noise for
each seed; caching the complete stochastic trunk output would change the
protocol. Cache keys must cover checkpoint revision, molecule annotations,
precision, masking, and other relevant input settings.

### 6. Add length-aware tiling and backend capability checks

`MLXFoldingTrunk.set_chunk_size` currently does nothing. Long pair grids,
padding, or many-chain assemblies need a bounded-memory contraction strategy
and overflow checks beyond the current short-protein regime. Keep an explicit
PyTorch fallback for unsupported inputs and preserve the native MSA and
non-protein paths.

Integrate these choices through explicit inference backends rather than
globally replacing `torch.Tensor.scatter_reduce_`. The latter workaround is
unnecessary for the tested operation on PyTorch 2.15 and changes behavior for
unrelated PyTorch code. The wrappers' plain MLX parameter dictionaries also
need deliberate serialization/device behavior if exposed through public APIs.
The reviewed wrappers detach tensors and target inference, so gradient-based
design/training needs its own supported path.

## Accuracy and benchmark limits

- The port explicitly pins `esm>=3.4.1,<3.5`, PyTorch 2.11, and MLX 0.32.
  Its complete package is not a supported drop-in installation for this 3.5.0
  checkout. Only selected components were exercised here.
- Its documented supported checkpoints are Fast/experimental, protein-only,
  single sequence per chain. Protein complexes are supported, but the
  MSA-capable standard model and DNA/RNA/ligands are outside its stated scope.
- The committed evaluation CSV contains 576 rows for **one 300M experimental
  checkpoint**: 24 proteins, lengths 64–217, four loop settings, three step
  settings, two seeds. At three loops, averaging seeds per protein, 20 versus
  50 steps gives mean TM-score change +0.00134 and worst change -0.0168 on
  7ELV. These data do not justify the same rule universally.
- `tools/check_accuracy.py:48–50` always takes its baseline from that 300M
  CSV, even if `--model 6B` is supplied. Extend it with a matched-model
  baseline before using it to certify a 6B optimization. The full raw 6B
  comparison tables behind the README's aggregate accuracy claims were not
  present in this checkout. This limits independent auditing of those claims;
  it does not establish that they are incorrect.
- Validate optimizations on longer proteins, multiple seeds and samples,
  multimer interfaces, and the native model variants. Use interface metrics
  such as DockQ and ipTM behavior alongside monomer TM-score and pLDDT.
  Keep quantization, adaptive stopping, and fewer diffusion steps separately
  attributable to their quality/runtime tradeoffs.

The next implementation should start with the already measured trunk adapter,
an explicit precision policy, and matched-model regression coverage. Then
integrate diffusion, compact pooling, DLPack transfers, and memory modes.
Sampling shortcuts should remain an independently validated option.

## Artifacts and rerunning

Measured JSON results, environment metadata, and diagnostic scripts are under
[`analysis/macos_mlx_review/`](analysis/macos_mlx_review/). The scripts are
assessment tools, not a production backend, and overwrite their result JSONs
when run. The trunk benchmark uses synthetic activations; the full-fold script
uses the cached checkpoints identified in `MACOS_ASSESSMENT.md`.

To reproduce on this machine, the temporary environment is
`/tmp/esm-mlx-review-venv`; the reviewed source is in
`/tmp/esmfold2-mlx-review`. For a fresh environment, install this repository's
runtime dependencies with PyTorch 2.15.0 and MLX/MLX-Metal 0.32.3, check out the
external revision above, and set `ESM_MLX_PORT` to its directory. Set
`ESM_FOLD_WEIGHTS` for a different native trunk checkpoint, or `ESM_HF_CACHE`
for a different cache root in the full-fold script. GPU access is required.

```sh
python analysis/macos_mlx_review/benchmark_trunks.py
python analysis/macos_mlx_review/benchmark_full_fold.py
python analysis/macos_mlx_review/benchmark_extras.py
```
