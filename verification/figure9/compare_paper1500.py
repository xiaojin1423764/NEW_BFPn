"""Plot freshly recomputed paper-geometry cases, preserving scoring distinctions."""
import csv
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=ROOT / "paper1500")
parser.add_argument("--energy", choices=["100", "230"])
parser.add_argument("--case", choices=["water100", "water230", "bone100", "bone230"])
args = parser.parse_args()
OUT = args.output.resolve()
REFERENCE = ROOT.parents[2] / "BFPn_GPU/fluka_inputs/paper_homogeneous"
CASES = ["water100", "water230", "bone100", "bone230"]
CASES = [c for c in CASES if not args.energy or c.endswith(args.energy)]
if args.case:
    CASES = [args.case]


def norm(y):
    y = np.maximum(y, 0)
    if y.max() <= 0:
        raise ValueError("Non-positive dose peak")
    return y / y.max()


def crossing(x, y, level):
    for i in range(int(y.argmax()), len(y)-1):
        if y[i] >= level >= y[i+1] and y[i] != y[i+1]:
            return float(x[i] + (level-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i]))
    raise ValueError(f"No distal crossing at {level}")


fig, axes = plt.subplots(len(CASES), 2, figsize=(12, 3.5*len(CASES)), layout="constrained", squeeze=False)
metrics = []
for row, case in enumerate(CASES):
    material = "water" if case.startswith("water") else "bone"
    energy = 100 if case.endswith("100") else 230
    folder = OUT / case
    if not (folder / "dose_components_audit.csv").exists() or not (folder / "idd_output.txt").exists():
        for ax in axes[row]:
            ax.set_title(f"{case}: calculation pending")
        continue
    d = np.genfromtxt(folder / "dose_components_audit.csv", delimiter=",", names=True)
    nx = json.loads((folder / "run_manifest.json").read_text())["user_grids"]["nx"]
    assert len(d) == nx and all(np.isfinite(d[name]).all() for name in d.dtype.names)
    for col, mode in enumerate(["primary", "total"]):
        ax = axes[row, col]
        raw = np.loadtxt(folder / ("idd_output.txt" if mode == "primary" else "idd_total_output.txt"))
        x = raw[:, 0]
        assert len(raw) == nx and np.allclose(x, d["depth_cm"])
        y = norm(raw[:, 1])
        target = np.loadtxt(ROOT / "target" / f"{case}_{mode}.csv", delimiter=",", skiprows=1)
        tx, ty = target.T
        if mode == "primary":
            diag = norm(d["primary_continuous"] if energy == 230 else d["primary_material"])
        else:
            diag = norm(d["primary_material"] + d["secondary_material"] - d["source_energy"])
        reference = np.loadtxt(REFERENCE / f"{material}_{energy}" / ("idd_primary_output.txt" if mode == "primary" else "idd_secondary_difference.txt"))
        fx = reference[:, 0]
        fy = norm(reference[:, 1 if mode == "primary" else 3])
        mask = (tx >= x[0]) & (tx <= x[-1])
        # Different depth grids: the PDF starts at 0.02 cm and this run at
        # 40/1500 cm. Do not extrapolate the PDF error outside overlap.
        err = 100 * (np.interp(tx[mask], x, diag) - ty[mask])
        ferr = 100 * (np.interp(tx[mask], x, y) - ty[mask])
        ref_on_grid = np.interp(x, fx, fy)
        rise = np.flatnonzero(fy[:int(fy.argmax())+1] >= .5)[0]
        p50 = float(np.interp(.5, fy[rise-1:rise+1], fx[rise-1:rise+1]))
        plateau = (x > 0) & (x < min(6, p50)) & (ref_on_grid > .1)
        delta = 100 * (y[plateau] - ref_on_grid[plateau])
        item = {"case": case, "mode": mode,
                "material_vs_fluka_delta_r80_mm": 10*(crossing(x,y,.8)-crossing(fx,fy,.8)),
                "material_vs_fluka_plateau_mae_pp": float(abs(delta).mean()),
                "material_vs_pdf_max_pp": float(abs(ferr).max()),
                "diagnostic_vs_pdf_max_pp": float(abs(err).max()),
                "diagnostic_vs_pdf_rmse_pp": float(np.sqrt((err**2).mean())),
                "diagnostic_vs_pdf_delta_r80_mm": 10*(crossing(x,diag,.8)-crossing(tx,ty,.8)),
                "material_entrance_peak_ratio": float(y[0]),
                "diagnostic_entrance_peak_ratio": float(diag[0])}
        metrics.append(item)
        ax.plot(fx, fy, "k--", lw=1, label="FLUKA")
        ax.plot(tx, ty, color="#d7351c", ls="--", lw=1.3, label="Original PDF red trace")
        ax.plot(x, y, color="#0072b2", lw=1.3, label="Recomputed: paper material dose")
        if not np.array_equal(y, diag):
            label = "Diagnostic: continuous primary" if mode == "primary" else "Diagnostic: material minus source"
            ax.plot(x, diag, color="#009e73", lw=1.3, ls="-.", label=label)
        ax.set(title=f"{material.title()} {energy} MeV | {mode}", xlabel="Depth (cm)", ylabel="Normalized IDD", xlim=(0,10 if energy==100 else 40), ylim=(-.02,1.06))
        ax.text(.03,.96,f"Material vs PDF: max {item['material_vs_pdf_max_pp']:.2f} pp\nDiagnostic vs PDF: max {item['diagnostic_vs_pdf_max_pp']:.2f} pp", transform=ax.transAxes, va="top", fontsize=8)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, loc="lower left")
fig.savefig(OUT / "comparison.png", dpi=170)
fig.savefig(OUT / "comparison.pdf")
if metrics:
    with (OUT / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)
for item in metrics:
    print(item)
