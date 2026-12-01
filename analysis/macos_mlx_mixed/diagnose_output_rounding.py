"""Numerical probe of half-output rounding, not an accelerated backend.

The diagnostic variant rounds GEMM inputs to half but computes their product
in strict float32. This isolates output/accumulation precision while retaining
half operand quantization. It is deliberately not a speed benchmark.
"""

import argparse
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.macos_mlx_precision import original_trunk as _trunk  # noqa: E402
from esm.models.esmfold2 import (  # noqa: E402
    ESMFold2InputBuilder,
    EsmFold2Model,
    ProteinInput,
    StructurePredictionInput,
)
from esm.models.esmfold2.layers import FoldingTrunk  # noqa: E402
from esm.models.esmfold2.mlx_backend import _trunk as runtime  # noqa: E402
from esm.models.esmfold2.mlx_backend import stats
from tools.benchmark_mlx import GFP, compare, snapshot  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--esmc-checkpoint", required=True)
    parser.add_argument("--ccd-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = EsmFold2Model.from_pretrained(
        args.checkpoint, load_esmc=False, device="cpu", esmc_precision="fp32"
    ).eval()
    model.load_esmc(args.esmc_checkpoint, precision="fp32")
    model.to("mps")
    model.set_kernel_backend(None)
    builder = ESMFold2InputBuilder(ccd_cache=args.ccd_cache)
    original_mm, original_forward = _trunk._half_mm, _trunk._forward_mixed
    current_runner = runtime.MlxTrunk
    setattr(runtime, "MlxTrunk", _trunk.MlxTrunk)
    probe_calls = 0

    def half_inputs_float32_output(x, weight):
        nonlocal probe_calls
        probe_calls += 1
        return x.astype(mx.float16).astype(mx.float32) @ weight.astype(mx.float32)

    outputs = {}
    rows = []
    try:
        for mode in ("torch", "float32", "mixed", "half_inputs_float32_output"):
            if mode == "half_inputs_float32_output":
                setattr(_trunk, "_half_mm", half_inputs_float32_output)
                # A distinct function identity avoids reusing the previous
                # compiled graph after replacing its process-local helper.
                setattr(
                    _trunk,
                    "_forward_mixed",
                    types.FunctionType(
                        original_forward.__code__,
                        original_forward.__globals__,
                        name="forward_output_precision_probe",
                    ),
                )
            model.set_mlx_backend(mode != "torch", dtype="float32")
            if mode not in ("torch", "float32"):
                for module in model.modules():
                    if isinstance(module, FoldingTrunk):
                        module._mlx_options = SimpleNamespace(
                            dtype="mixed", max_tokens=512, atom_pooling=False
                        )
            result = builder.fold(
                model,
                StructurePredictionInput(
                    sequences=[ProteinInput(id="A", sequence=GFP)]
                ),
                num_loops=3,
                num_sampling_steps=20,
                num_diffusion_samples=1,
                seed=args.seed,
                lm_dropout=0.0,
            )
            outputs[mode] = snapshot(result)
            row = {
                "mode": mode,
                "seed": args.seed,
                "comparison_vs_torch": compare(outputs[mode], outputs["torch"]),
                "backend_stats": stats(model),
            }
            if "float32" in outputs:
                row["comparison_vs_mlx_float32"] = compare(
                    outputs[mode], outputs["float32"]
                )
            if mode == "half_inputs_float32_output":
                assert probe_calls > 0, "the diagnostic helper did not run"
                row["probe_trace_calls"] = probe_calls
            rows.append(row)
            print(json.dumps(row), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    finally:
        setattr(_trunk, "_half_mm", original_mm)
        setattr(_trunk, "_forward_mixed", original_forward)
        setattr(runtime, "MlxTrunk", current_runner)


if __name__ == "__main__":
    main()
