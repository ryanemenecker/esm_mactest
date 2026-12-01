"""Compare native float32 ESMFold2 across isolated PyTorch MPS versions.

Run once per interpreter, reusing the same checkpoint and settings. Save
baseline snapshots with --snapshot-dir, then supply that directory as
--reference-dir to subsequent versions. MLX execution stays disabled.
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esm.models.esmfold2 import (  # noqa: E402
    ESMFold2InputBuilder,
    EsmFold2Model,
    ProteinInput,
    StructurePredictionInput,
)
from tools.benchmark_mlx import (  # noqa: E402
    CASES,
    agreement_passed,
    compare,
    profile_stages,
    snapshot,
)


def save_snapshot(path, values):
    np.savez_compressed(
        path,
        coordinates=values["coordinates"],
        plddt=values["plddt"],
        ptm=np.array([values["ptm"] is not None, values["ptm"] or 0.0]),
        iptm=np.array([values["iptm"] is not None, values["iptm"] or 0.0]),
    )


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as saved:
        return {
            "coordinates": saved["coordinates"],
            "plddt": saved["plddt"],
            **{
                key: float(saved[key][1]) if saved[key][0] else None
                for key in ("ptm", "iptm")
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--esmc-checkpoint", required=True)
    parser.add_argument("--ccd-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 3, 6])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--captured-trunks",
        type=Path,
        help="trusted native activation file from compare_layers.py",
    )
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("an Apple GPU is required")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    args.snapshot_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "environment": {
            "python": sys.version,
            "macos": platform.mac_ver()[0],
            "torch": torch.__version__,
            "torch_git": torch.version.git_version,
            "torch_file": torch.__file__,
            **{
                key: os.getenv(key, "unset")
                for key in (
                    "PYTORCH_MPS_FAST_MATH",
                    "PYTORCH_MPS_PREFER_METAL",
                    "PYTORCH_ENABLE_MPS_FALLBACK",
                )
            },
        },
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "precision": "native PyTorch float32, MLX disabled, 3 requested loops, 20 steps, 1 sample, lm_dropout=0",
        "rows": [],
    }

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    model = EsmFold2Model.from_pretrained(
        args.checkpoint, load_esmc=False, device="cpu", esmc_precision="fp32"
    ).eval()
    model.load_esmc(args.esmc_checkpoint, precision="fp32")
    model.to("mps")
    model.set_kernel_backend(None)
    model.set_mlx_backend(False)
    builder = ESMFold2InputBuilder(ccd_cache=args.ccd_cache)
    sync = torch.mps.synchronize
    for name in args.cases:
        input = StructurePredictionInput(
            sequences=[
                ProteinInput(id=chr(65 + i), sequence=s)
                for i, s in enumerate(CASES[name])
            ]
        )

        def fold(seed):
            return builder.fold(
                model,
                input,
                num_loops=3,
                num_sampling_steps=20,
                num_diffusion_samples=1,
                seed=seed,
                lm_dropout=0.0,
            )

        fold(args.seeds[0])
        sync()
        times = []
        for repeat in range(args.repeats):
            sync()
            start = time.perf_counter()
            result = fold(args.seeds[0])
            sync()
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            print(
                json.dumps(
                    {
                        "case": name,
                        "torch": torch.__version__,
                        "repeat": repeat,
                        "seconds": elapsed,
                    }
                ),
                flush=True,
            )
        comparisons = []
        finite = True
        for i, seed in enumerate(args.seeds):
            if i:
                result = fold(seed)
            values = snapshot(result)
            finite &= bool(np.isfinite(values["coordinates"]).all())
            filename = f"{name}_seed{seed}.npz"
            save_snapshot(args.snapshot_dir / filename, values)
            if args.reference_dir:
                comparisons.append(
                    {
                        "seed": seed,
                        **compare(values, load_snapshot(args.reference_dir / filename)),
                    }
                )
        row = {
            "case": name,
            "length": sum(map(len, CASES[name])),
            "median_s": statistics.median(times),
            "times_s": times,
            "timing_spread_ratio": max(times) / min(times),
            "timing_stable": max(times) / min(times) <= 1.2,
            "coordinates_finite": finite,
            "comparisons": comparisons,
            "agreement_passed": agreement_passed(comparisons, 0.1, 0.02)
            if comparisons
            else None,
        }
        if args.profile:
            row["stage_profile_s"] = profile_stages(
                model, lambda: fold(args.seeds[0]), sync
            )
        report["rows"].append(row)
        print(json.dumps(row), flush=True)
        save()
    if args.captured_trunks:
        captured = torch.load(
            args.captured_trunks, map_location="cpu", weights_only=False
        )
        rows = []
        with torch.no_grad():
            for item in captured["captures"]:
                if item["module"] != "folding_trunk":
                    continue
                actual = model.folding_trunk(
                    item["pair"].to("mps"),
                    None if item["mask"] is None else item["mask"].to("mps"),
                ).cpu()
                expected = item["output"]
                delta = actual.double() - expected.double()
                rms = float(delta.square().mean().sqrt())
                rows.append(
                    {
                        "call": item["call"],
                        "rms": rms,
                        "relative_rms": rms
                        / float(expected.double().square().mean().sqrt()),
                        "max_abs": float(delta.abs().max()),
                    }
                )
        report["identical_input_trunks"] = rows
        print(json.dumps({"identical_input_trunks": rows}), flush=True)
        save()
    if args.reference_dir:
        report["agreement_passed"] = all(r["agreement_passed"] for r in report["rows"])
        save()
        if not report["agreement_passed"]:
            parser.exit(
                1, "Numerical limits exceeded; timings and comparisons saved.\n"
            )


if __name__ == "__main__":
    main()
