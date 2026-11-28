#!/usr/bin/env python3
"""Compare the 500k-history FLUKA water-230 MeV IDD with the solver."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
CASE = ROOT / "water230_smoke"
SOLVER = Path(__file__).resolve().parents[1] / "results" / (
    "water230_nx2000_ng500_angle11_page30_I_IV_baseline"
)
OUT = Path(__file__).resolve().parents[1] / "results"


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, comments="#")
    return data[:, 0], data[:, 1]


def normalized(values: np.ndarray) -> np.ndarray:
    peak = np.max(values)
    return values / peak if peak > 0.0 else values.copy()


def crossing(x: np.ndarray, y: np.ndarray, peak: int, level: float, step: int) -> float:
    i = peak
    while 0 <= i + step < len(x):
        j = i + step
        if (y[i] - level) * (y[j] - level) <= 0.0:
            if y[j] == y[i]:
                return float(x[i])
            f = (level - y[i]) / (y[j] - y[i])
            return float(x[i] + f * (x[j] - x[i]))
        i = j
    return float("nan")


def metrics(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    yn = normalized(y)
    peak = int(np.argmax(yn))
    return {
        "peak_cm": float(x[peak]),
        "p90_cm": crossing(x, yn, peak, 0.9, -1),
        "d90_cm": crossing(x, yn, peak, 0.9, 1),
        "d20_cm": crossing(x, yn, peak, 0.2, 1),
        "entrance_normalized": float(yn[0]),
        "peak_value": float(y[peak]),
    }


def shape_error(x: np.ndarray, y: np.ndarray, xr: np.ndarray, yr: np.ndarray) -> float:
    got = normalized(y)
    ref = np.interp(x, xr, normalized(yr))
    valid = ref > 0.02
    return float(np.mean(np.abs(got[valid] - ref[valid])))


def main() -> None:
    xf_p, yf_p = load(CASE / "water230_fluka_primary_idd.txt")
    xf_t, yf_t = load(CASE / "water230_fluka_total_idd.txt")
    xs_p, ys_p = load(SOLVER / "idd_output.txt")
    xs_t, ys_t = load(SOLVER / "idd_total_output.txt")

    if not np.array_equal(xf_p, xf_t):
        raise RuntimeError("FLUKA primary and total depth grids differ")
    if not np.array_equal(xs_p, xs_t):
        raise RuntimeError("solver primary and total depth grids differ")

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5), sharex=True, layout="constrained")

    left = axes[0]
    left.plot(xs_p, normalized(ys_p), color="#2878b5", linewidth=1.9, label="Solver Eq. (112)")
    left.plot(xf_p, normalized(yf_p), color="#d28e20", linewidth=1.45, linestyle="--", label="FLUKA BEAMPART")
    left.set_title("Water 230 MeV - Primary", loc="left", fontsize=12)
    left.set_ylabel("Normalized IDD")
    left.set_xlabel("Depth (cm)")
    left.set_xlim(0.0, 40.0)
    left.set_ylim(bottom=0.0)
    left.grid(alpha=0.22)
    left.legend(loc="upper right", frameon=False, fontsize=9)

    right = axes[1]
    right.plot(xs_t, normalized(ys_t), color="#2d8a56", linewidth=1.9, label="Solver Eqs. (112)+(113)")
    right.plot(xf_t, normalized(yf_t), color="#202124", linewidth=1.45, linestyle="--", label="FLUKA all particles")
    right.set_title("Water 230 MeV - Total", loc="left", fontsize=12)
    right.set_ylabel("Normalized IDD")
    right.set_xlabel("Depth (cm)")
    right.set_xlim(0.0, 40.0)
    right.set_ylim(bottom=0.0)
    right.grid(alpha=0.22)
    right.legend(loc="upper right", frameon=False, fontsize=9)

    fig.suptitle("Projected Boltzmann versus FLUKA IDD (500,000 histories)", fontsize=16)
    fig.savefig(OUT / "water230_solver_vs_fluka_idd.png", dpi=220)
    fig.savefig(OUT / "water230_solver_vs_fluka_idd.pdf")
    plt.close(fig)

    rows = [
        ("solver_primary", metrics(xs_p, ys_p)),
        ("fluka_primary", metrics(xf_p, yf_p)),
        ("solver_total", metrics(xs_t, ys_t)),
        ("fluka_total", metrics(xf_t, yf_t)),
    ]
    lines = ["curve,peak_cm,p90_cm,d90_cm,d20_cm,entrance_normalized,peak_value"]
    for name, row in rows:
        lines.append(",".join([name] + [f"{row[key]:.10g}" for key in (
            "peak_cm", "p90_cm", "d90_cm", "d20_cm", "entrance_normalized", "peak_value"
        )]))
    lines += [
        "",
        f"primary_mean_abs_shape_error_where_fluka_gt_0.02,{shape_error(xs_p, ys_p, xf_p, yf_p):.10g}",
        f"total_mean_abs_shape_error_where_fluka_gt_0.02,{shape_error(xs_t, ys_t, xf_t, yf_t):.10g}",
    ]
    secondary_solver = ys_t - ys_p
    secondary_fluka = yf_t - yf_p
    lines += [
        f"solver_secondary_integral_fraction,{np.trapezoid(secondary_solver, xs_t) / np.trapezoid(ys_t, xs_t):.10g}",
        f"fluka_secondary_integral_fraction,{np.trapezoid(secondary_fluka, xf_t) / np.trapezoid(yf_t, xf_t):.10g}",
    ]
    (CASE / "water230_solver_fluka_metrics.csv").write_text("\n".join(lines) + "\n", encoding="ascii")
    print(OUT / "water230_solver_vs_fluka_idd.png")
    print(CASE / "water230_solver_fluka_metrics.csv")


if __name__ == "__main__":
    main()
