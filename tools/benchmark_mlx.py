"""Compare the optional MLX backend with matched PyTorch folds on Apple silicon.

Example:
    python tools/benchmark_mlx.py --checkpoint /path/to/ESMFold2 \
        --esmc-checkpoint /path/to/ESMC-6B --output /tmp/mlx-results.json

Loading/compilation are excluded from the timings. This is a numerical
regression/latency benchmark, not a structure-accuracy benchmark.
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from importlib.metadata import version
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
from esm.models.esmfold2.mlx_backend import stats  # noqa: E402

UBIQUITIN = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)
SECOND_CHAIN = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATSLRILNNGHAFNVEFDD"
GFP = (
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQ"
    "ERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTP"
    "IGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"
)
CASES = {
    "ubiquitin": [UBIQUITIN],
    "gfp": [GFP],
    "heterodimer": [UBIQUITIN, SECOND_CHAIN],
}


def snapshot(result):
    return {
        "coordinates": np.asarray(result.complex.atom_coordinates, dtype=np.float64)
        .reshape(-1, 3)
        .copy(),
        "plddt": result.plddt.float().cpu().numpy().copy(),
        "ptm": None if result.ptm is None else float(result.ptm),
        "iptm": None if result.iptm is None else float(result.iptm),
    }


def compare(actual, expected):
    x, y = actual["coordinates"], expected["coordinates"]
    finite = bool(np.isfinite(x).all())
    if finite:
        x, y = x - x.mean(0), y - y.mean(0)
        u, _, v = np.linalg.svd(x.T @ y)
        rotation = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
        rmsd = float(np.sqrt(np.mean(np.sum((x @ rotation - y) ** 2, axis=-1))))
    else:
        rmsd = None
    return {
        "coordinates_finite": finite,
        "aligned_all_atom_rmsd": rmsd,
        "max_abs_plddt_difference": float(
            np.max(np.abs(actual["plddt"] - expected["plddt"]))
        ),
        **{
            f"abs_{key}_difference": None
            if actual[key] is None or expected[key] is None
            else abs(actual[key] - expected[key])
            for key in ("ptm", "iptm")
        },
    }


def agreement_passed(comparisons, max_rmsd, max_score_delta):
    return all(
        c["coordinates_finite"]
        and c["aligned_all_atom_rmsd"] is not None
        and c["aligned_all_atom_rmsd"] <= max_rmsd
        and all(
            c[key] is None or np.isfinite(c[key]) and c[key] <= max_score_delta
            for key in (
                "max_abs_plddt_difference",
                "abs_ptm_difference",
                "abs_iptm_difference",
            )
        )
        for c in comparisons
    )


def profile_stages(model, fold, sync):
    """A separate, instrumented fold; nested confidence work is counted once."""
    totals = {}
    handles = []
    for name in (
        "esmc",
        "inputs_embedder",
        "language_model",
        "lm_encoder",
        "folding_trunk",
        "parcae_coda",
        "confidence_head",
    ):
        module = getattr(model, name, None)
        if module is None:
            continue
        start = {}

        def before(*_, clock=start):
            sync()
            clock["start"] = time.perf_counter()

        def after(*_, clock=start, key=name):
            sync()
            totals[key] = totals.get(key, 0.0) + time.perf_counter() - clock["start"]

        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after))
    original = model.structure_head.sample

    def sample(*args, **kwargs):
        sync()
        start = time.perf_counter()
        output = original(*args, **kwargs)
        sync()
        totals["diffusion"] = totals.get("diffusion", 0.0) + time.perf_counter() - start
        return output

    model.structure_head.sample = sample
    try:
        sync()
        start = time.perf_counter()
        fold()
        sync()
        totals["other"] = time.perf_counter() - start - sum(totals.values())
    finally:
        model.structure_head.sample = original
        for handle in handles:
            handle.remove()
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="biohub/ESMFold2")
    parser.add_argument("--esmc-checkpoint", default=None)
    parser.add_argument("--ccd-cache", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--loops", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float32")
    parser.add_argument("--max-rmsd", type=float, default=0.1)
    parser.add_argument("--max-score-delta", type=float, default=0.02)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="record a separate synchronized stage profile",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not torch.backends.mps.is_available():
        parser.error("an Apple GPU is required")
    import mlx.core as mx

    torch.set_num_threads(4)
    model = EsmFold2Model.from_pretrained(
        args.checkpoint, load_esmc=False, device="cpu", esmc_precision="fp32"
    ).eval()
    if model.esmc is None:
        model.load_esmc(args.esmc_checkpoint or model.config.esmc_id, precision="fp32")
    model.to("mps")
    model.set_kernel_backend(None)
    builder = ESMFold2InputBuilder(ccd_cache=args.ccd_cache)
    report: dict[str, Any] = {
        "environment": {
            "macos": platform.mac_ver()[0],
            "torch": torch.__version__,
            "mlx": version("mlx"),
            "MLX_ENABLE_TF32": os.getenv("MLX_ENABLE_TF32", "unset"),
        },
        "settings": {
            **vars(args),
            "output": str(args.output),
            "ccd_cache": str(args.ccd_cache),
        },
        "rows": [],
        "timing_protocol": "rotating mode order, untimed warmup before every timed fold",
    }

    modes = {"torch": None, "mlx_trunk": args.dtype, "mlx_trunk_pool": args.dtype}

    def select(mode):
        model.set_mlx_backend(
            modes[mode] is not None,
            dtype=modes[mode] or "float32",
            atom_pooling=mode == "mlx_trunk_pool",
        )

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def sync():
        mx.synchronize()
        torch.mps.synchronize()

    for case_index, name in enumerate(args.cases):
        chains = CASES[name]
        input = StructurePredictionInput(
            sequences=[
                ProteinInput(id=chr(65 + i), sequence=seq)
                for i, seq in enumerate(chains)
            ]
        )

        def fold(seed):
            return builder.fold(
                model,
                input,
                num_loops=args.loops,
                num_sampling_steps=args.steps,
                num_diffusion_samples=1,
                seed=seed,
                lm_dropout=0.0,
            )

        snapshots = {}
        rows: dict[str, dict[str, Any]] = {}
        for mode in modes:
            select(mode)
            snapshots[mode] = {}
            for seed in args.seeds:
                snapshots[mode][seed] = snapshot(fold(seed))
            sync()
            print(
                json.dumps({"case": name, "mode": mode, "phase": "numerical"}),
                flush=True,
            )

        for mode in modes:
            comparisons = [
                {
                    "seed": seed,
                    **compare(snapshots[mode][seed], snapshots["torch"][seed]),
                }
                for seed in args.seeds
            ]
            row: dict[str, Any] = {
                "case": name,
                "length": sum(map(len, chains)),
                "mode": mode,
                "times_s": [],
                "comparisons": comparisons,
            }
            row["agreement_vs_torch"] = agreement_passed(
                comparisons, args.max_rmsd, args.max_score_delta
            )
            row["agreement_passed"] = row["agreement_vs_torch"]
            rows[mode] = row
            report["rows"].append(row)

        # Reconfigure outside the timer and warm each newly derived graph.
        # Rotating order spreads load/thermal drift across all configurations.
        names = list(modes)
        for repeat in range(args.repeats):
            offset = (repeat + case_index) % len(names)
            for mode in names[offset:] + names[:offset]:
                select(mode)
                fold(args.seeds[0])
                sync()
                start = time.perf_counter()
                fold(args.seeds[0])
                sync()
                elapsed = time.perf_counter() - start
                rows[mode]["times_s"].append(elapsed)
                rows[mode]["backend_stats"] = stats(model)
                save()
                print(
                    json.dumps(
                        {
                            "case": name,
                            "mode": mode,
                            "repeat": repeat,
                            "seconds": elapsed,
                        }
                    ),
                    flush=True,
                )

        for mode, row in rows.items():
            times = row["times_s"]
            row["median_s"] = statistics.median(times)
            row["timing_spread_ratio"] = max(times) / min(times)
            row["timing_stable"] = max(times) / min(times) <= 1.2
            if mode != "torch" and not any(
                v["trunk_calls"] for v in row["backend_stats"].values()
            ):
                raise RuntimeError(
                    "MLX trunk never ran; refusing to label the fallback as MLX"
                )
            if mode == "mlx_trunk_pool" and not any(
                v["pool_calls"] for v in row["backend_stats"].values()
            ):
                raise RuntimeError("MLX pooling never ran")
            if args.profile and mode != "torch":
                select(mode)
                fold(args.seeds[0])
                row["stage_profile_s"] = profile_stages(
                    model, lambda: fold(args.seeds[0]), sync
                )
            print(json.dumps(row), flush=True)
        for row in rows.values():
            row["speedup_vs_torch"] = rows["torch"]["median_s"] / row["median_s"]
        report["agreement_passed"] = all(r["agreement_passed"] for r in report["rows"])
        save()
    if not report["agreement_passed"]:
        parser.exit(1, "Numerical agreement limits exceeded; see the saved report.\n")
    if not all(row["timing_stable"] for row in report["rows"]):
        print(
            "Timing spread exceeds 20%; rerun before drawing precise speedup conclusions.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
