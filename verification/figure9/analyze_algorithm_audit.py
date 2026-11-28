"""Summarize the completed algorithm/scoring/domain audit without rerunning CUDA."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def curve(path):
    a = np.loadtxt(path)
    y = np.maximum(a[:, 1], 0)
    return a[:, 0], y / y.max()


fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
rows = []
for col, case in enumerate(["water230", "bone230"]):
    ax = axes[0, col]
    target = np.loadtxt(ROOT / "target" / f"{case}_primary.csv", delimiter=",", skiprows=1)
    tx, ty = target.T
    ax.plot(tx, ty, "r--", label="Target PDF")
    paths = [("Original 1 cm domain", ROOT / "runs" / case / "idd_output.txt"),
             ("No transverse transport (diagnostic)", ROOT / f"audit-{case}-no-transport/idd_output.txt")]
    if case == "water230":
        paths.append(("8 cm domain, coarse transverse grid", ROOT / "audit-water230-wide-primary/idd_output.txt"))
    for name, path in paths:
        x, y = curve(path)
        err = 100 * (np.interp(tx, x, y) - ty)
        rows.append({"case": case, "variant": name, "entrance_peak_ratio": float(y[0]),
                     "max_pdf_trace_difference_pp": float(abs(err).max())})
        ax.plot(x, y, label=name)
    ax.set(title=f"{case} primary", xlabel="Depth (cm)", ylabel="Normalized IDD", xlim=(0, 40))
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)

d = np.genfromtxt(ROOT / "audit-water230/dose_components_audit.csv", delimiter=",", names=True)
x = d["depth_cm"]
ax = axes[1, 0]
for label, y in [("Material I: primary + secondary", d["primary_material"] + d["secondary_material"]),
                 ("Previous diagnostic total III", d["last_total"])]:
    ax.plot(x, np.maximum(y, 0) / np.maximum(y, 0).max(), label=label)
t = np.loadtxt(ROOT / "target/water230_total.csv", delimiter=",", skiprows=1)
ax.plot(t[:, 0], t[:, 1], "r--", label="Target PDF total")
ax.set(title="water230: scoring definitions on the same state", xlabel="Depth (cm)", ylabel="Normalized IDD", xlim=(0, 40))
ax.legend(fontsize=8)
ax.grid(alpha=.2)

ax = axes[1, 1]
for label, key in [("Primary material I", "primary_material"),
                   ("Primary continuous V", "primary_continuous"),
                   ("Secondary material I", "secondary_material"),
                   ("Positive source energy moment", "source_energy")]:
    ax.plot(x, d[key], label=label)
ax.set(title="water230: raw dose components (1 cm domain)", xlabel="Depth (cm)", ylabel="Solver units", xlim=(0, 40))
ax.legend(fontsize=8)
ax.grid(alpha=.2)
fig.savefig(ROOT / "algorithm_audit.png", dpi=160)
fig.savefig(ROOT / "algorithm_audit.pdf")
with (ROOT / "algorithm_audit_metrics.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

summary = {
    "variants": rows,
    "diagnostic_total_equals_material_minus_source_max_abs_residual": float(abs(d["last_total"] - (d["primary_material"] + d["secondary_material"] - d["source_energy"])).max()),
    "primary_continuous_minus_true_stopping_max_abs": float(abs(d["primary_continuous"] - d["primary_stopping"]).max()),
    "audit_build_primary_max_abs_difference": float(abs(np.loadtxt(ROOT / "audit-water230/idd_output.txt") - np.loadtxt(ROOT / "runs/water230/idd_output.txt")).max()),
    "audit_build_total_max_abs_difference": float(abs(np.loadtxt(ROOT / "audit-water230/idd_total_output.txt") - np.loadtxt(ROOT / "runs/water230/idd_total_output.txt")).max()),
    "limitations": "No-transport is a homogeneous-medium diagnostic, not the original PDE run. 8-cm domain retained Ny=Nz=10, giving dy=dz=0.8 cm; it is a domain-sensitivity check, not transverse grid convergence. Raw components sampled every 5 steps."
}
(ROOT / "algorithm_audit_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
