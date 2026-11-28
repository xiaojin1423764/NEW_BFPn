#!/usr/bin/env python3
"""Reproduce Figure 9 from the archived solver outputs.

This intentionally does not rerun the protected historical binary.  The report
records that the binary was built from a dirty worktree, so replaying its saved
IDD outputs is the only bitwise-reproducible Figure 9 path.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_BASE = Path("/home/xj/BFPn_GPU_Solver")
CASES = (("water", 100), ("water", 230), ("bone", 100), ("bone", 230))


def curve(path: Path, column: int = 1) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, comments="#")
    values = np.maximum(data[:, column], 0.0)
    peak = float(np.max(values))
    if peak <= 0.0:
        raise ValueError(f"curve has no positive peak: {path}")
    return data[:, 0], values / peak


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "figure9_reproduced",
    )
    args = parser.parse_args()

    report = args.base / "results/three_problems_diagnostic_report_20260922"
    water = args.base / "results/v3c_figure8_shared_water230_source_20260926"
    water_base = args.base / "results/coupled_primary_split_4case_20260921"
    bone = args.base / "results/v3c_figure8_lowE_stopping_audit_20260928"
    fluka = args.base / "fluka_inputs/paper_homogeneous"

    fig, axes = plt.subplots(4, 2, figsize=(12, 13), constrained_layout=True)
    rows: list[dict[str, str | float]] = []
    for row, (material, energy) in enumerate(CASES):
        case = f"{material}{energy}"
        panels = (
            ("primary", "idd_output.txt", "idd_primary_output.txt", 1),
            ("primary + secondary", "idd_total_output.txt", "idd_secondary_difference.txt", 3),
        )
        for column_index, (mode, output, reference, fluka_column) in enumerate(panels):
            xf, yf = curve(fluka / f"{material}_{energy}" / reference, fluka_column)
            if material == "bone":
                xb, yb = curve(bone / "baseline" / case / output)
                xc, yc = curve(bone / "uniform_0p99" / case / output)
            else:
                xb, yb = curve(water_base / case / output)
                xc, yc = curve(water / case / output)
            if xb.shape != xc.shape or not np.allclose(xb, xc):
                raise ValueError(f"baseline/candidate grids differ for {case} {mode}")

            reference_on_grid = np.interp(xc, xf, yf)
            baseline_linf = float(np.max(np.abs(yb - reference_on_grid)))
            candidate_residual = np.abs(yc - reference_on_grid)
            candidate_linf = float(np.max(candidate_residual))
            linf_depth = float(xc[int(np.argmax(candidate_residual))])
            rows.append(
                {
                    "case": case,
                    "mode": mode,
                    "baseline_linf": baseline_linf,
                    "candidate_linf": candidate_linf,
                    "candidate_linf_depth_cm": linf_depth,
                    "baseline_peak_cm": float(xb[int(np.argmax(yb))]),
                    "candidate_peak_cm": float(xc[int(np.argmax(yc))]),
                    "fluka_peak_cm": float(xf[int(np.argmax(yf))]),
                }
            )

            axis = axes[row, column_index]
            axis.plot(xf, yf, "k--", lw=1.7, label="FLUKA")
            axis.plot(xb, yb, color="#888888", lw=1.3)
            axis.plot(xc, yc, color="#087e8b", lw=1.6)
            axis.set(
                xlim=(0, 10 if energy == 100 else 40),
                ylim=(-0.02, 1.07),
                title=f"{material.title()} {energy} MeV | {mode}",
                xlabel="Depth x (cm)",
                ylabel="Normalized IDD",
            )
            axis.grid(alpha=0.2)
            axis.text(
                0.03,
                0.94,
                f"Linf={linf_depth:.2f} cm/{candidate_linf * 100:.2f} pp",
                transform=axis.transAxes,
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            )
            axis.legend(fontsize=8, frameon=False, loc="lower left")

    args.output.mkdir(parents=True, exist_ok=True)
    image = args.output / "figure9_reproduced.png"
    fig.savefig(image, dpi=180)
    fig.savefig(image.with_suffix(".pdf"))
    plt.close(fig)

    metrics = args.output / "figure9_metrics.csv"
    with metrics.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    archived = report / "v3c_figure8_uniform_bone_metrics.csv"
    archived_rows = list(csv.DictReader(archived.open(encoding="ascii")))
    if len(archived_rows) != len(rows):
        raise RuntimeError("archived Figure 9 metrics have an unexpected row count")
    for got, expected in zip(rows, archived_rows):
        if got["case"] != expected["case"] or got["mode"] != expected["mode"]:
            raise RuntimeError("Figure 9 metric order differs from the archive")
        for key in ("baseline_linf", "candidate_linf", "candidate_linf_depth_cm"):
            if not np.isclose(float(got[key]), float(expected[key]), rtol=0.0, atol=1.0e-13):
                raise RuntimeError(f"Figure 9 metric mismatch: {got['case']} {key}")

    print(image)
    print(metrics)
    print("Archived Figure 9 metrics reproduced to 1e-13 absolute tolerance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
