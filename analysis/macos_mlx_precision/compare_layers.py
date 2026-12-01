"""Capture native GFP activations and audit MLX on identical layer inputs.

Activation files are local torch artifacts, not packaged benchmark data.
Only load activation files produced by this script in a trusted directory.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.macos_mlx_precision import original_trunk as legacy  # noqa: E402
from analysis.macos_mlx_precision import selective_trunk as selective  # noqa: E402
from esm.models.esmfold2 import (  # noqa: E402
    ESMFold2InputBuilder,
    EsmFold2Model,
    ProteinInput,
    StructurePredictionInput,
)
from esm.models.esmfold2.layers import FoldingTrunk  # noqa: E402
from esm.models.esmfold2.mlx_backend import _trunk  # noqa: E402
from esm.models.esmfold2.mlx_backend.interop import to_mlx  # noqa: E402
from tools.benchmark_mlx import GFP, snapshot  # noqa: E402


def metrics(actual, expected):
    delta = actual.astype(mx.float32) - expected.astype(mx.float32)
    rms = mx.sqrt(mx.mean(delta * delta))
    scale = mx.sqrt(mx.mean(expected * expected))
    values = mx.stack(
        [rms, rms / mx.maximum(scale, 1e-12), mx.max(mx.abs(delta)), scale]
    )
    rms, relative, maximum, scale = values.tolist()
    return {
        "rms": rms,
        "relative_rms": relative,
        "max_abs": maximum,
        "reference_rms": scale,
    }


def transition(p, z, mixed):
    h = mx.fast.layer_norm(z, p["ln_w"], p["ln_b"], _trunk._EPS)
    projected = legacy._half_mm(h, p["ffn_in"]) if mixed else h @ p["ffn_in"]
    a, b = mx.split(projected, 2, axis=-1)
    hidden = (a * mx.sigmoid(a)) * b
    return legacy._half_mm(hidden, p["ffn_out"]) if mixed else hidden @ p["ffn_out"]


def selective_transition(p, z):
    h = mx.fast.layer_norm(z, p["ln_w"], p["ln_b"], _trunk._EPS)
    projected = (
        selective._half_mm(h, p["ffn_in"])
        if p["ffn_in"].dtype == mx.float16
        else h @ p["ffn_in"]
    )
    a, b = mx.split(projected, 2, axis=-1)
    return ((a * mx.sigmoid(a)) * b) @ p["ffn_out"]


def capture(args):
    model = EsmFold2Model.from_pretrained(
        args.checkpoint, load_esmc=False, device="cpu", esmc_precision="fp32"
    ).eval()
    model.load_esmc(args.esmc_checkpoint, precision="fp32")
    model.to("mps")
    model.set_kernel_backend(None)
    captures = []
    handles = []
    active = {}
    for name, module in model.named_modules():
        if not isinstance(module, FoldingTrunk):
            continue

        def before(module, positional, kwargs, name=name):
            pair = positional[0] if positional else kwargs["pair"]
            mask = kwargs.get("pair_attention_mask")
            if len(positional) > 1:
                mask = positional[1]
            item = {
                "module": name,
                "call": sum(c["module"] == name for c in captures),
                "pair": pair.detach().cpu().clone(),
                "mask": None if mask is None else mask.detach().cpu().clone(),
            }
            captures.append(item)
            active[name] = item

        def after(module, positional, output, name=name):
            active[name]["output"] = output.detach().cpu().clone()

        handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
        handles.append(module.register_forward_hook(after))
    builder = ESMFold2InputBuilder(ccd_cache=args.ccd_cache)
    try:
        result = builder.fold(
            model,
            StructurePredictionInput(sequences=[ProteinInput(id="A", sequence=GFP)]),
            num_loops=3,
            num_sampling_steps=20,
            num_diffusion_samples=1,
            seed=args.seed,
            lm_dropout=0.0,
        )
    finally:
        for handle in handles:
            handle.remove()
    args.activations.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seed": args.seed,
            "checkpoint": args.checkpoint,
            "captures": captures,
            "fold": snapshot(result),
        },
        args.activations,
    )
    print(
        json.dumps({"captured": [(x["module"], x["call"]) for x in captures]}),
        flush=True,
    )


def audit(args):
    data = torch.load(args.activations, map_location="cpu", weights_only=False)
    model = EsmFold2Model.from_pretrained(
        args.checkpoint, load_esmc=False, device="mps"
    ).eval()
    model.set_kernel_backend(None)
    rows: list[dict[str, Any]] = []
    report = {"seed": data["seed"], "rows": rows, "replay": []}
    block_float = mx.compile(lambda p, z, mask: _trunk._forward([p], z, mask))
    block_mixed = mx.compile(lambda p, z, mask: legacy._forward_mixed([p], z, mask))
    block_selective = mx.compile(
        lambda p, z, mask: selective._forward_mixed([p], z, mask)
    )
    tri_float = mx.compile(_trunk._triangle)
    tri_mixed = mx.compile(legacy._triangle_mixed)
    trans_float = mx.compile(lambda p, z: transition(p, z, False))
    trans_mixed = mx.compile(lambda p, z: transition(p, z, True))
    trans_selective = mx.compile(selective_transition)
    for item in data["captures"]:
        if args.modules and item["module"] not in args.modules:
            continue
        trunk = model.get_submodule(item["module"])
        fp = _trunk.MlxTrunk(trunk, "float32").params
        hp = legacy.MlxTrunk(trunk, "mixed").params
        tp = selective.MlxTrunk(
            trunk, "mixed" if item["module"] == "folding_trunk" else "float32"
        ).params
        native = item["pair"].to("mps")
        mask = None if item["mask"] is None else item["mask"].to("mps")
        mmask = None if mask is None else to_mlx(mask)
        zf = zh = zt = to_mlx(native)
        with torch.no_grad():
            for index, block in enumerate(trunk.blocks):
                block_input = native
                for stage, key, outgoing in (
                    ("outgoing", "out", True),
                    ("incoming", "in", False),
                    ("transition", None, False),
                ):
                    common = to_mlx(native)
                    if key is not None:
                        update = getattr(block, f"tri_mul_{key}")(native, mask=mask)
                        f = tri_float(fp[index][key], common, mmask, outgoing)
                        h = tri_mixed(hp[index][key], common, mmask, outgoing)
                        t = f
                    else:
                        next_native = block.pair_transition(native)
                        update = next_native - native
                        f = trans_float(fp[index], common)
                        h = trans_mixed(hp[index], common)
                        t = trans_selective(tp[index], common)
                    expected = to_mlx(update)
                    row = {
                        "module": item["module"],
                        "call": item["call"],
                        "block": index,
                        "stage": stage,
                        "float32": metrics(f, expected),
                        "mixed": metrics(h, expected),
                        "selective": metrics(t, expected),
                    }
                    rows.append(row)
                    native = native + update if key is not None else next_native
                zf = block_float(fp[index], zf, mmask)
                zh = block_mixed(hp[index], zh, mmask)
                zt = block_selective(tp[index], zt, mmask)
                expected = to_mlx(native)
                rows.append(
                    {
                        "module": item["module"],
                        "call": item["call"],
                        "block": index,
                        "stage": "cumulative",
                        "float32": metrics(zf, expected),
                        "mixed": metrics(zh, expected),
                        "selective": metrics(zt, expected),
                        "native_input_rms": float(block_input.square().mean().sqrt()),
                    }
                )
        replay = {
            "module": item["module"],
            "call": item["call"],
            "native_vs_captured": metrics(
                to_mlx(native), to_mlx(item["output"].to("mps"))
            ),
        }
        report["replay"].append(replay)
        print(json.dumps({**replay, "last_block": rows[-1]}), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["capture", "audit"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--esmc-checkpoint")
    parser.add_argument("--ccd-cache", type=Path)
    parser.add_argument("--activations", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--modules", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.phase == "capture":
        capture(args)
    else:
        audit(args)


if __name__ == "__main__":
    main()
