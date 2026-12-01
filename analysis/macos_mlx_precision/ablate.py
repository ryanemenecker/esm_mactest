"""Screen precision policies on captured native tensors and complete GFP folds."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.macos_mlx_precision import original_trunk as legacy_runtime  # noqa: E402
from analysis.macos_mlx_precision.compare_layers import metrics  # noqa: E402
from analysis.macos_mlx_precision.policies import (  # noqa: E402
    POLICIES,
    forward,
    install,
    parameters,
)
from esm.models.esmfold2 import (
    ESMFold2InputBuilder,
    EsmFold2Model,
    ProteinInput,
    StructurePredictionInput,
)  # noqa: E402
from esm.models.esmfold2.layers import FoldingTrunk  # noqa: E402
from esm.models.esmfold2.mlx_backend import _trunk, stats  # noqa: E402
from esm.models.esmfold2.mlx_backend.interop import to_mlx  # noqa: E402
from tools.benchmark_mlx import GFP, compare, snapshot  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--esmc-checkpoint", required=True)
    parser.add_argument("--ccd-cache", type=Path, required=True)
    parser.add_argument("--activations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policies", nargs="+", choices=list(POLICIES), default=list(POLICIES)
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = torch.load(args.activations, map_location="cpu", weights_only=False)
    model = EsmFold2Model.from_pretrained(
        args.checkpoint, load_esmc=False, device="cpu", esmc_precision="fp32"
    ).eval()
    model.load_esmc(args.esmc_checkpoint, precision="fp32")
    model.to("mps")
    model.set_kernel_backend(None)
    builder = ESMFold2InputBuilder(ccd_cache=args.ccd_cache)
    original = _trunk.MlxTrunk
    report = {"rows": []}

    def save(row):
        report["rows"].append(row)
        print(json.dumps(row), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def fold():
        return snapshot(
            builder.fold(
                model,
                StructurePredictionInput(
                    sequences=[ProteinInput(id="A", sequence=GFP)]
                ),
                num_loops=3,
                num_sampling_steps=20,
                num_diffusion_samples=1,
                seed=data["seed"],
                lm_dropout=0.0,
            )
        )

    reference = fold()
    model.set_mlx_backend(dtype="float32")
    strict = fold()
    save({"mode": "mlx_float32", "vs_torch": compare(strict, reference)})
    setattr(_trunk, "MlxTrunk", legacy_runtime.MlxTrunk)
    try:
        model.set_mlx_backend(dtype="float32")
        for module in model.modules():
            if isinstance(module, FoldingTrunk):
                module._mlx_options = SimpleNamespace(
                    dtype="mixed", max_tokens=512, atom_pooling=False
                )
        legacy = fold()
    finally:
        setattr(_trunk, "MlxTrunk", original)
    save(
        {
            "mode": "original_mixed",
            "vs_torch": compare(legacy, reference),
            "vs_float32": compare(legacy, strict),
        }
    )
    try:
        for name in args.policies:
            policy = POLICIES[name]
            config = install(_trunk, original, policy)
            model.set_mlx_backend(dtype="float32")
            for name_, module in model.named_modules():
                if isinstance(module, FoldingTrunk) and (
                    not policy.main_only or name_ == "folding_trunk"
                ):
                    module._mlx_options = SimpleNamespace(
                        dtype="mixed", max_tokens=512, atom_pooling=False
                    )
            actual = fold()
            row = {
                "mode": name,
                "policy": config,
                "vs_torch": compare(actual, reference),
                "vs_float32": compare(actual, strict),
                "stats": stats(model),
                "captured_trunks": [],
            }
            full = original(model.folding_trunk, "float32").params
            fn = mx.compile(forward(policy))
            p = parameters(full, policy)
            for item in data["captures"]:
                if item["module"] != "folding_trunk":
                    continue
                x = to_mlx(item["pair"].to("mps"))
                mask = None if item["mask"] is None else to_mlx(item["mask"].to("mps"))
                out = fn(p, x, mask)
                row["captured_trunks"].append(
                    {
                        "call": item["call"],
                        **metrics(out, to_mlx(item["output"].to("mps"))),
                    }
                )
            save(row)
    finally:
        setattr(_trunk, "MlxTrunk", original)


if __name__ == "__main__":
    main()
