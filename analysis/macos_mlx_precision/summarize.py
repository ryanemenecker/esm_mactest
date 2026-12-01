"""Export the identical-activation audit as CSV and a scientific plot."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.audit.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_layer.csv").open("w", newline="") as out:
        fields = [
            "module",
            "call",
            "block",
            "stage",
            "mode",
            "rms",
            "relative_rms",
            "max_abs",
            "reference_rms",
        ]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for row in report["rows"]:
            for mode in ("float32", "mixed", "selective"):
                writer.writerow(
                    {**{key: row[key] for key in fields[:4]}, "mode": mode, **row[mode]}
                )
    rows = [
        r
        for r in report["rows"]
        if r["module"] == "folding_trunk"
        and r["call"] == 0
        and r["stage"] == "cumulative"
    ]
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for key, label, color in [
        ("float32", "Float32 MLX", "#0072B2"),
        ("mixed", "Original mixed", "#D55E00"),
        ("selective", "Selective mixed", "#009E73"),
    ]:
        ax.semilogy(
            [r["block"] + 1 for r in rows],
            [r[key]["relative_rms"] for r in rows],
            label=label,
            color=color,
            linewidth=2,
        )
    ax.axvline(
        8.5,
        color="#777777",
        linestyle="--",
        linewidth=1,
        label="End of selected half GEMMs",
    )
    ax.set(
        xlabel="Main trunk block (1-based)",
        ylabel="RMS error / native activation RMS",
        title="GFP: identical captured input, cumulative layer error",
    )
    ax.grid(True, which="major", alpha=0.2)
    ax.legend(frameon=False, loc="best", fontsize=9)
    fig.savefig(args.output_dir / "per_layer.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
