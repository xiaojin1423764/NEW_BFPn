"""Append the water230 PCG/Galerkin Eq. (25) results to the Figure 9 PDF."""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf

BASE = Path(__file__).resolve().parent / "eq112_113_weak_reference_secondary"
TARGET = BASE / "figure9_idd_uv_angle11_vs21_errors.pdf"
BACKUP = TARGET.with_name(TARGET.stem + "_before_convergence_append.pdf")
SUMMARY = BASE / "water230_pcg_galerkin_convergence_summary.pdf"
LOGLOG = BASE / "water230_pcg_galerkin_convergence_loglog.pdf"


def main():
    results = {}
    for method in ("pcg", "galerkin"):
        folder = BASE / f"water230_{method}_psi_order" / "eq25_angular_convergence"
        assert json.loads((folder / "analysis_status.json").read_text())["complete"]
        results[method] = json.loads((folder / "summary.json").read_text())

    fig = plt.figure(figsize=(14, 10), facecolor="white")
    fig.text(.055, .935, "Water 230 MeV | PCG and Galerkin angular convergence", fontsize=21, weight="bold")
    fig.text(.055, .89, "Eq. (25) integrated-moment Cauchy errors | complete depth interval: 0-40 cm", fontsize=13)
    fig.text(.055, .85, "Angular grids: 11 x 11, 21 x 21, 41 x 41; 2000 depth steps; 500 energy groups; 14 x 14 lateral cells.", fontsize=11)
    ax = fig.add_axes([.055, .48, .89, .29])
    ax.axis("off")
    rows = []
    for method in ("pcg", "galerkin"):
        for r in results[method]["full_depth_results"]:
            rows.append(["PCG" if method == "pcg" else "Galerkin",
                         r["component"].replace("psi", r"$\psi_") + "$",
                         f'{r["error_11_21"]:.8f}', f'{r["error_21_41"]:.8f}',
                         f'{r["error_ratio"]:.6f}', f'{r["observed_order_actual_spacing"]:.6f}'])
    table = ax.table(cellText=rows, colLabels=["Method", "Moment", "E(11,21)", "E(21,41)", "Error ratio", "Richardson p"],
                     loc="center", cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_facecolor("#e2e8f0" if i == 0 else ("#f8fafc" if i % 2 else "white"))
        if i == 0:
            cell.set_text_props(weight="bold")
    fig.text(.055, .425, r"$E_\ell(N,M)=\Delta x\,\Delta E\sum_{s,g}|\Psi_\ell^{(N)}(s,g)-\Psi_\ell^{(M)}(s,g)|$", fontsize=16)
    fig.text(.055, .378, r"$h_N=2/(N+1),\qquad E(11,21)/E(21,41)=(h_{11}^{p}-h_{21}^{p})/(h_{21}^{p}-h_{41}^{p})$", fontsize=15)
    notes = [
        "Actual grid spacings are unequal refinements; p is fitted using the equation above (ideal p=2 ratio: 3.25390625).",
        "PCG: both Cauchy errors decrease; full-depth observed orders are 1.825 and 1.757.",
        "Galerkin: psi1 error increases on refinement; p=0.029 does not demonstrate stable convergence. psi2: p=1.313.",
        "Psi is primary + secondary integrated over y,z,u,v. Absolute values are taken after this integration.",
        "This applies Eq. (25) to angular refinement, with fixed depth/energy/lateral grids; it is an integrated-moment order.",
        "Three grids alone do not establish asymptotic convergence. Original secondary-source angular sampling is retained.",
    ]
    for i, note in enumerate(notes):
        fig.text(.055, .315 - i * .038, note, fontsize=10.5)
    fig.text(.055, .045, "Reference: 2504.00340v1.pdf, Eq. (25). Data: water230_{pcg,galerkin}_psi_order/eq25_angular_convergence/summary.json", fontsize=9, color="#475569")
    fig.savefig(SUMMARY)
    plt.close(fig)

    # Paper Fig. 1 style: adjacent-grid Cauchy error versus the coarse step.
    # Unequal refinement ratios make this slope differ from Richardson p.
    h = [2 / 12, 2 / 22]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.8))
    fig.subplots_adjust(left=.075, right=.97, top=.80, bottom=.29, wspace=.28)
    fig.suptitle("Water 230 MeV | Eq. (25) errors vs angular step", fontsize=20, y=.95)
    fig.text(.075, .88, "Paper Fig. 1 style: two adjacent-grid differences from the 11 / 21 / 41 solutions; depth interval 0-40 cm.", fontsize=11)
    slopes = []
    for k, ax in enumerate(axes):
        for method, marker, color in (("pcg", "o", "#087f8c"), ("galerkin", "s", "#bf5327")):
            r = results[method]["full_depth_results"][k]
            errors = [r["error_11_21"], r["error_21_41"]]
            slope = math.log(errors[0] / errors[1]) / math.log(h[0] / h[1])
            label = "PCG" if method == "pcg" else "Galerkin"
            ax.loglog(h, errors, marker=marker, color=color, linewidth=2, markersize=7,
                      label=f"{label}: slope = {slope:.4f}")
            slopes.append(dict(method=label, component=r["component"], coarse_steps=h,
                               errors=errors, loglog_slope=slope,
                               richardson_order=r["observed_order_actual_spacing"]))
        anchor = results["pcg"]["full_depth_results"][k]["error_21_41"] * .7
        ax.loglog(h, [anchor * (v / h[1]) ** 2 for v in h], "--", color="0.4", label="slope 2 guide")
        ax.set_title(rf"$\psi_{k+1}$", fontsize=17)
        ax.set_xlabel(r"Coarse angular step $h_N=2/(N+1)$")
        ax.set_ylabel(r"Eq. (25) Cauchy error $E(N,M)$")
        ax.set_xticks(h, ["2/12\n11 vs 21", "2/22\n21 vs 41"])
        ax.minorticks_off()
        ax.grid(True, which="both", alpha=.25)
        ax.legend(fontsize=10)
    fig.text(.075, .19, r"Plotted slope: $p_{\rm plot}=\log[E(11,21)/E(21,41)]\,/\,\log(h_{11}/h_{21})$.", fontsize=13)
    fig.text(.075, .14, "Refinement ratios are 22/12 and 42/22, not identical. This plot slope differs from the Richardson p in the summary table.", fontsize=10.5)
    fig.text(.075, .095, "Only two error points are available: they define a line but cannot test linearity. A third adjacent error requires another grid (e.g. 81).", fontsize=10.5)
    fig.text(.075, .05, "Galerkin psi1 has a negative plotted slope: its Cauchy difference increases on refinement. The slope-2 lines are visual guides.", fontsize=10.5)
    fig.savefig(LOGLOG)
    fig.savefig(LOGLOG.with_suffix(".png"), dpi=150)
    plt.close(fig)
    LOGLOG.with_suffix(".json").write_text(json.dumps(slopes, indent=2) + "\n")

    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
    original = pymupdf.open(BACKUP)
    document = pymupdf.open(BACKUP)
    summary = pymupdf.open(SUMMARY)
    document.insert_pdf(summary)
    page = document.new_page(width=1008, height=1390)
    for i, method in enumerate(("pcg", "galerkin")):
        y = 25 + i * 680
        label = "PCG" if method == "pcg" else "Galerkin"
        page.insert_text((35, y + 20), f"Water 230 MeV | {label}: cumulative Eq. (25) errors and observed angular order", fontsize=15)
        plot = pymupdf.open(BASE / f"water230_{method}_psi_order/eq25_angular_convergence/eq25_angular_convergence.pdf")
        page.show_pdf_page(pymupdf.Rect(20, y + 40, 988, y + 656), plot, 0)
        plot.close()
    loglog = pymupdf.open(LOGLOG)
    document.insert_pdf(loglog)
    loglog.close()
    metadata = document.metadata
    metadata["subject"] = (metadata.get("subject", "") + " Water230 PCG/Galerkin 11/21/41 Eq.(25) angular convergence appended.")
    document.set_metadata(metadata)
    temporary = TARGET.with_suffix(".tmp.pdf")
    document.save(temporary, garbage=3, deflate=True)
    document.close()
    check = pymupdf.open(temporary)
    assert len(check) == len(original) + 3
    for i in range(len(original)):
        assert check[i].get_text() == original[i].get_text()
        assert hashlib.sha256(check[i].get_pixmap().samples).digest() == hashlib.sha256(original[i].get_pixmap().samples).digest()
    text = check[len(original)].get_text()
    for value in ("1.825092", "1.757381", "0.029133", "1.313126"):
        assert value in text, value
    assert "slope = 1.7680" in check[-1].get_text()
    assert "slope = -0.0766" in check[-1].get_text()
    print(f"Verified {len(original)} unchanged original pages + 3 appended pages; Richardson orders and log-log slopes present.")
    check.close()
    original.close()
    summary.close()
    os.replace(temporary, TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
