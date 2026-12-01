"""Separate RNG-stream differences from attention math across Torch versions."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--reference-arrays", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    arrays = {}
    for seed in (0, 1, 3, 6):
        torch.manual_seed(seed)
        torch.mps.manual_seed(seed)
        arrays[f"uniform_{seed}"] = torch.rand(4096, device="mps").cpu().numpy()
        arrays[f"normal_{seed}"] = torch.randn(1, 1904, 3, device="mps").cpu().numpy()
        arrays[f"rotation_noise_{seed}"] = (
            torch.randn(1, 3, 3, device="mps").cpu().numpy()
        )
    rng = np.random.default_rng(7331)
    for name, shape in (
        ("esmc_attention", (1, 40, 240, 64)),
        ("biased_attention", (1, 8, 32, 32)),
    ):
        q, k, v = [
            torch.from_numpy(rng.standard_normal(shape, dtype=np.float32)).to("mps")
            for _ in range(3)
        ]
        bias = None
        if name == "biased_attention":
            bias = torch.from_numpy(
                rng.standard_normal(shape[:-1] + (shape[-2],), dtype=np.float32)
            ).to("mps")
        arrays[name] = (
            F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
            .cpu()
            .numpy()
        )
    np.savez_compressed(args.arrays, **arrays)
    rows = []
    reference = (
        np.load(args.reference_arrays, allow_pickle=False)
        if args.reference_arrays
        else None
    )
    try:
        for name, array in arrays.items():
            row: dict[str, Any] = {
                "name": name,
                "shape": list(array.shape),
                "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            }
            if reference is not None:
                diff = array.astype(np.float64) - reference[name].astype(np.float64)
                row.update(
                    {
                        "bitwise_equal": bool(np.array_equal(array, reference[name])),
                        "max_abs": float(np.max(np.abs(diff))),
                        "rms": float(np.sqrt(np.mean(diff * diff))),
                    }
                )
            rows.append(row)
    finally:
        if reference is not None:
            reference.close()
    args.output.write_text(
        json.dumps({"torch": torch.__version__, "rows": rows}, indent=2) + "\n"
    )
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
