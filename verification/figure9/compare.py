"""Compare newly computed IDD against PDF vector traces and FLUKA tables."""
import csv
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parents[2] / "BFPn_GPU/fluka_inputs/paper_homogeneous"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--angle", type=int, choices=[11, 21], default=11)
args = parser.parse_args()
suffix = "" if args.angle == 11 else f"_angle{args.angle}"


def normalize(values):
    values = np.maximum(values, 0)
    return values / np.max(values)


def crossing(x, y, level):
    for i in range(int(np.argmax(y)), len(y)-1):
        if y[i] >= level >= y[i+1] and y[i] != y[i+1]:
            return float(x[i] + (level-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i]))
    raise ValueError(f"Missing distal crossing {level}")


fig, axes = plt.subplots(4, 2, figsize=(12, 14), layout="constrained")
rows = []
for row, case in enumerate(["water100", "water230", "bone100", "bone230"]):
    material = "water" if case.startswith("water") else "bone"
    energy = 100 if case.endswith("100") else 230
    for col, mode in enumerate(["primary", "total"]):
        axis = axes[row, col]
        target = np.loadtxt(ROOT / "target" / f"{case}_{mode}.csv", delimiter=",", skiprows=1)
        tx, ty = target.T
        name = "idd_output.txt" if mode == "primary" else "idd_total_output.txt"
        file = ROOT / f"runs{suffix}" / case / name
        fxdata = np.loadtxt(REFERENCE / f"{material}_{energy}" / ("idd_primary_output.txt" if mode == "primary" else "idd_secondary_difference.txt"))
        fx = fxdata[:, 0]
        fy = normalize(fxdata[:, 1 if mode == "primary" else 3])
        axis.plot(fx, fy, "k--", lw=1, label="FLUKA")
        axis.plot(tx, ty, color="#d7351c", ls="--", lw=1.7, label="PDF red vector trace")
        if file.exists():
            data = np.loadtxt(file)
            x, y = data[:, 0], normalize(data[:, 1])
            axis.plot(x, y, color="#0072b2", lw=1.2, label="NEW-BFPn recomputed")
            # SVG coordinate rounding can move the first 0.02-cm node by
            # a few 1e-5 cm. Keep that node; interpolate at the endpoint.
            mask = (tx >= x[0] - 1e-4) & (tx <= x[-1] + 1e-4)
            residual = 100*(np.interp(tx[mask], x, y)-ty[mask])
            ref = np.interp(x, fx, fy)
            before = np.where(fy[:int(np.argmax(fy))+1] >= .5)[0][0]
            p50 = float(np.interp(.5, fy[before-1:before+1], fx[before-1:before+1]))
            plateau = (x > 0) & (x < min(6, p50)) & (ref > .1)
            delta = 100*(y[plateau]-ref[plateau])
            metrics = {"case": case, "mode": mode,
                       "pdf_trace_linf_pp": float(np.max(np.abs(residual))),
                       "pdf_trace_rmse_pp": float(np.sqrt(np.mean(residual**2))),
                       "pdf_trace_delta_r80_mm": 10*(crossing(x,y,.8)-crossing(tx,ty,.8)),
                       "pdf_trace_delta_peak_mm": 10*(x[int(np.argmax(y))]-tx[int(np.argmax(ty))]),
                       "fluka_delta_r80_mm": 10*(crossing(x,y,.8)-crossing(fx,fy,.8)),
                       "fluka_delta_w80_20_mm": 10*((crossing(x,y,.2)-crossing(x,y,.8))-(crossing(fx,fy,.2)-crossing(fx,fy,.8))),
                       "fluka_plateau_mae_pp": float(np.mean(np.abs(delta))),
                       "fluka_plateau_rmse_pp": float(np.sqrt(np.mean(delta**2)))}
            rows.append(metrics)
            axis.text(.03, .92, f"PDF trace max difference: {metrics['pdf_trace_linf_pp']:.3f} pp\nR80 difference: {metrics['pdf_trace_delta_r80_mm']:+.3f} mm", transform=axis.transAxes, va="top", fontsize=8)
        axis.set(title=f"{material.title()} {energy} MeV | {mode}", xlabel="Depth (cm)", ylabel="Normalized IDD", xlim=(0,10 if energy==100 else 40), ylim=(-.02,1.06))
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
fig.savefig(ROOT / f"comparison{suffix}.png", dpi=160)
fig.savefig(ROOT / f"comparison{suffix}.pdf")
if rows:
    with (ROOT / f"comparison{suffix}_metrics.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows: print(row)
