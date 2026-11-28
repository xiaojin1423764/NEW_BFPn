#!/usr/bin/env python3
"""Extract and plot paper-style FLUKA integrated depth-dose curves.

The source runs are the homogeneous water/bone cases generated from
2504.00340v1.  USRBIN fort.51 contains total dose in GeV/g per primary.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COORD_RE = re.compile(
    r"(?P<axis>[XYZ]) coordinate: from\s+"
    r"(?P<lo>[-+0-9.E]+) to\s+(?P<hi>[-+0-9.E]+) cm,\s+"
    r"(?P<n>\d+) bins"
)
FLOAT_RE = re.compile(r"[-+]?\d+\.\d+E[-+]\d+")
CASES = (("water", 100), ("water", 230), ("bone", 100), ("bone", 230))


def parse_usrbin(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="ascii", errors="replace").splitlines()
    axes: dict[str, tuple[float, float, int]] = {}
    data_start = None
    error_start = None
    for index, line in enumerate(lines):
        match = COORD_RE.search(line)
        if match:
            axes[match.group("axis")] = (
                float(match.group("lo")),
                float(match.group("hi")),
                int(match.group("n")),
            )
        if "Data follow in a matrix" in line:
            data_start = index + 1
        if "Percentage errors follow" in line:
            error_start = index + 1
            break

    if data_start is None or error_start is None or set(axes) != {"X", "Y", "Z"}:
        raise ValueError(f"invalid USRBIN listing: {path}")

    nx, ny, nz = (axes[a][2] for a in ("X", "Y", "Z"))
    needed = nx * ny * nz

    def read_values(start: int, stop: int) -> np.ndarray:
        values: list[float] = []
        for line in lines[start:stop]:
            values.extend(float(item) for item in FLOAT_RE.findall(line))
            if len(values) >= needed:
                break
        if len(values) < needed:
            raise ValueError(f"expected {needed} USRBIN values in {path}")
        return np.asarray(values[:needed], dtype=float)

    dose = read_values(data_start, error_start).reshape((nz, ny, nx))
    errors = read_values(error_start, len(lines)).reshape((nz, ny, nx))
    xlo, xhi, _ = axes["X"]
    ylo, yhi, _ = axes["Y"]
    zlo, zhi, _ = axes["Z"]
    dx = (xhi - xlo) / nx
    dy = (yhi - ylo) / ny
    depth = zlo + (np.arange(nz) + 0.5) * ((zhi - zlo) / nz)
    idd = dose.sum(axis=(1, 2)) * dx * dy
    # For a 1 x 1 transverse mesh this is simply dose times 64 cm^2.
    # Keep the average relative error as a diagnostic for each depth bin.
    relative_error = errors.mean(axis=(1, 2))
    return depth, idd, relative_error


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/xj/BFPn_GPU_Solver/fluka_inputs/paper_homogeneous"),
    )
    parser.add_argument("--output-root", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    curves: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for material, energy in CASES:
        case = args.source_root / f"{material}_{energy}"
        listing = case / f"paper_{material}_{energy}_fort51_sum.lis"
        depth, idd, error = parse_usrbin(listing)
        peak = float(np.max(idd))
        normalized = idd / peak if peak > 0 else idd
        output = args.output_root / f"idd_{material}_{energy}_total.csv"
        np.savetxt(
            output,
            np.column_stack((depth, idd, normalized, error)),
            delimiter=",",
            header="depth_cm,idd_GeV_cm2_per_primary,normalized_idd,relative_error",
            comments="",
        )
        curves[(material, energy)] = (depth, normalized, error)

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True, constrained_layout=True)
    colors = {100: "#1769aa", 230: "#d1495b"}
    for axis, material, title in zip(axes, ("water", "bone"), ("Water", "Bone")):
        for energy in (100, 230):
            depth, normalized, error = curves[(material, energy)]
            axis.plot(depth, normalized, lw=1.5, color=colors[energy], label=f"{energy} MeV")
            axis.fill_between(
                depth,
                np.maximum(normalized * (1.0 - error / 100.0), 0.0),
                normalized * (1.0 + error / 100.0),
                color=colors[energy],
                alpha=0.08,
                linewidth=0,
            )
        axis.set_title(title)
        axis.set_xlabel("Depth (cm)")
        axis.set_xlim(0.0, 40.0)
        axis.set_ylim(bottom=0.0)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Normalized IDD (peak = 1)")
    fig.suptitle("FLUKA integrated depth dose, total dose (fort.51)")
    fig.savefig(args.output_root / "idd_total_curves.png", dpi=220)
    fig.savefig(args.output_root / "idd_total_curves.pdf")

    summary = args.output_root / "README.md"
    summary.write_text(
        """# FLUKA IDD curves

The curves are extracted from the homogeneous paper cases generated from
`2504.00340v1.pdf`, using the total-dose USRBIN `fort.51` output.

For each depth bin, the integrated depth dose is computed as
`IDD(x) = sum(D(x,y,z) * dy * dz)`. The source meshes have 1 x 1
transverse bins over [-4, 4] cm in each direction and 4000 depth bins
over [0, 40] cm. CSV values are per primary in the FLUKA dose units
(GeV/g); the integrated column includes the transverse area factor.
The plotted curves are normalized independently to their Bragg peak.

Files: `idd_total_curves.png`, `idd_total_curves.pdf`, and one CSV per
material/energy case.
""",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
