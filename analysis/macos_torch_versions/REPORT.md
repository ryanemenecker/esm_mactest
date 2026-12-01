# PyTorch MPS versions and mixed-precision rollback

December 1, 2026. The mixed-precision experiment has been reverted. Newer
PyTorch nightlies run this repository without a source port and show a
provisional native-float32 speed improvement, but GFP numerical agreement
and same-version reproducibility remain unresolved. Existing environments,
dependency bounds and lockfile versions were not upgraded.

## Rollback

The active API rejects `dtype="mixed"`. Its compiled graph, selective weight
conversions, helper-trunk policy, counters and benchmark option were removed.
Float32 MLX, the original explicit all-float16 option, compact pooling,
DLPack transfers and PyTorch fallback remain as before the mixed experiment.
Float32 is still the default when enabling MLX; PyTorch remains the overall
default. The all-float16 option retains its documented approximate status.

Historical reports and data are preserved. Archived mixed/selected math now
backs the research scripts, rather than leaving the experiment in the
production path. The updated guide documents the rollback.

Validation: **404 CPU tests passed**, plus **23 focused checks** consisting
of 14 actual MPS executions and 9 CPU contracts. The added CPU contract
checks that the removed mixed option is rejected. Ruff, formatting, targeted
typing and diff checks passed. These checks ran on the previously tested
base/2.15 environments, not on the nightlies.

## Which version was being used?

- All prior real pretrained GPU timing and MLX comparisons used **2.15.0**,
  loaded from the user's existing `esm` environment.
- The repository base requirement is `torch>=2.11.0`; its existing Pixi
  lockfile resolves **2.11.0**. That separate environment was used for base
  compatibility/CPU regression checks, not the recent speed measurements.
- The optional Apple-silicon MLX extra requires `torch>=2.15` for the tested
  MPS/DLPack path. The original Mac assessment also found that the complete
  backbone smoke test failed an int64 reduction under 2.11 and worked in 2.15.
- The CUDA feature separately pins 2.11 to match a version-specific compiled
  wheel. A Mac experiment is not a reason to change that pin globally.

On December 1 the official PyPI index and GitHub's latest release both list
[2.15.0 as the latest stable release](https://github.com/pytorch/pytorch/releases/tag/v2.15.0).
Thus the existing GPU work was already using the latest stable version.
The [upstream schedule](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)
tentatively places 2.16 on December 22; that is a plan, not a released wheel.

## What was tried

Two official arm64 nightly wheels were installed into separate temporary
environments inheriting the same existing Python dependencies:

| Build | Git revision |
| --- | --- |
| 2.15.0 baseline | `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e` |
| 2.16.0.dev20261130 | `af1d942f8f63bd38a2970291979fcce6850c9cc5` |
| 2.17.0.dev20261201 | `1776997c771aabca59d7fa645ff5bc134f7916ba` |

Both nightlies imported and ran on the Apple GPU. No repository source port
was needed. The [MPS developers' 2.16 preview](https://huggingface.co/blog/mps-pytorch-2-15#a-sneak-peek-at-pytorch-216)
describes more attention execution on Metal, command-buffer scheduling work,
and migrations away from MPSGraph. Those are plausible opportunities, not
evidence that published LLM speedups transfer directly to protein folding.

## Matched native PyTorch timing

Apple M5 Max, 128 GiB, macOS 26.6.2, Python 3.12.16. The same cached standard
ESMFold2 and ESMC-6B snapshots were used throughout:

- ESMFold2: `8fc3ff471022fdce52c77030685eb775de0c00a3`.
- ESMC-6B: `45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a`.

All computation stays native PyTorch float32, with MLX disabled, highest
float32 matmul policy, `PYTORCH_MPS_FAST_MATH=0`, and no CPU-fallback or
prefer-Metal overrides. Requested loops remain 3, sampling steps 20,
samples 1 and language-model dropout 0. Each version uses one untimed warmup
then three synchronized timed folds. Loading/compilation and separately
instrumented profiles are excluded. Numerical checks use seeds 0, 1, 3, 6.

| Input | 2.15.0 | 2.16 nightly | 2.17 nightly |
| --- | ---: | ---: | ---: |
| Ubiquitin, 76 residues | 0.893 s | 0.815 s | 0.810 s |
| GFP, 238 residues | 7.927 s | 7.537 s | 7.538 s |
| Two chains, 136 residues | 2.516 s | 2.311 s | 2.318 s |

These are approximately **1.05–1.10× throughput**, or **4.9–9.3% lower
latency**, relative to the stable baseline. All timing spreads were small
(max/min <= 1.023). The versions ran sequentially rather than interleaving
individual folds across processes, so the ratios remain provisional.

A repeat of unchanged 2.15 after both nightlies gave **7.912 s** for GFP,
versus 7.927 s initially (0.2% difference). This supports a real approximately
5% GFP latency improvement on these builds, rather than a large baseline
timing outlier. There is no meaningful performance difference between the
two nightlies in this small benchmark.

Separate instrumented stage profiles show improvements in several stages,
including the main trunk and diffusion, but are not uninstrumented kernel
timings and do not isolate a specific upstream patch as the cause.

## Numerical checks and their limits

Ubiquitin and the arbitrary two-chain input pass the existing 0.1 Å all-atom
aligned RMSD / 0.02 confidence-difference gates on all four seeds for both
nightlies. All coordinates were finite. GFP fails:

| Comparison against original 2.15 run | Max GFP RMSD | Max pLDDT difference (0–1) |
| --- | ---: | ---: |
| 2.16 nightly | 0.92715 Å | 0.07644 |
| 2.17 nightly | 1.09895 Å | 0.09209 |
| Unchanged 2.15 repeat | 0.20329 Å | 0.02121 |

The largest differences occur on seed 6. The 2.16 and 2.17 runs also exceed
the coordinate gate on seed 3. A fixed seed alone is therefore insufficient
to establish native-identical full predictions, even before changing the
PyTorch version. The unchanged-version repeat must not be omitted when
interpreting the nightly differences.

Additional isolation checks:

- All four previously captured native GFP main-trunk inputs replay **bit for
  bit** under 2.15, 2.16 and 2.17: maximum difference 0 on all calls. This
  directly verifies identical-input trunk agreement across these builds.
- Twelve small MPS RNG probes (uniform, normal and rotation noise over the
  four seeds) match bit for bit across versions. This does not prove every
  random draw in a complete fold matches.
- An ESMC-shaped unmasked float32 attention probe matches bit for bit. A
  representative biased float32 attention probe differs by maximum
  **3.28e-7**, RMS **3.43e-8**, for both nightlies versus 2.15.

These observations locate measurable differences outside the captured
trunk and are consistent with attention-kernel changes. They do not prove
that this one attention operation explains all GFP drift. Quantifying the
downstream effect requires identical full conditioning and sampled noise,
plus repeated runs. No biological accuracy regression or improvement has
been established by this computational comparison.

The nightlies are faster candidates, but this small panel does not validate
them as numerically equivalent replacements. Keep 2.15 as the working stable
environment for now, and revisit the next stable release with broader
reproducibility checks. No nightly was installed into the user's base
environment. The combined MLX path was not benchmarked under the nightlies;
these speed ratios apply to native PyTorch execution only.

## Artifacts and reproduction

- [Summary](summary.json).
- [2.15 baseline](torch215_comparison.json),
  [2.16 nightly](torch216_comparison.json),
  [2.17 nightly](torch217_comparison.json), and
  [unchanged-version GFP repeat](torch215_repeat_gfp.json).
- [2.15 probes](torch215_primitives.json),
  [2.16 probes](torch216_primitives.json),
  [2.17 probes](torch217_primitives.json), with the
  [probe script](probe_primitives.py).

Run `tools/benchmark_torch_mps.py` in each isolated interpreter:

```sh
PYTORCH_MPS_FAST_MATH=0 python tools/benchmark_torch_mps.py \
  --checkpoint /path/to/ESMFold2 --esmc-checkpoint /path/to/ESMC-6B \
  --ccd-cache /path/to/ccd_directory --snapshot-dir /tmp/torch215-predictions \
  --output /tmp/torch215.json --profile
```

For a subsequent build, use a different snapshot/output directory and add
`--reference-dir /tmp/torch215-predictions`. Add `--captured-trunks` with the
trusted activation artifact from the earlier layer audit to reproduce the
bitwise trunk checks. The tool saves timings and comparisons before exiting
with status 1 for failed numerical gates. Prediction NPZ files and temporary
environments remain outside the repository.
