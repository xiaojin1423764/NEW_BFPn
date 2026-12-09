"""Plot the completed bone230 centered-FD/DST-I runs using the report's scores."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_sine_galerkin_bone230 import BASE, REF, normalized, score


def main():
    output = BASE / "centered_fd_bone230"
    curves = {}
    for angle in (11, 21):
        folder = output / f"angle{angle}" / "full"
        assert json.loads((folder / "status.json").read_text())["complete"]
        measured = score(folder)
        recorded = json.loads((folder / "metrics.json").read_text())
        for component in ("primary", "total"):
            for key, value in recorded[component].items():
                np.testing.assert_allclose(measured[component][key], value, rtol=1e-12, atol=1e-12)
        dose = np.genfromtxt(folder / "dose_components_audit.csv", delimiter=",", names=True)
        total = dose["primary_material"] + dose["secondary_material"]
        np.testing.assert_allclose(
            total, np.loadtxt(folder / "idd_total_output.txt")[:, 1], rtol=0, atol=1e-10
        )
        curves[angle] = {
            "depth": dose["depth_cm"],
            "primary": normalized(dose["primary_continuous"]),
            "total": normalized(total),
            "metrics": measured,
        }
    np.testing.assert_array_equal(curves[11]["depth"], curves[21]["depth"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(left=.075, right=.98, bottom=.16, top=.87, hspace=.38, wspace=.21)
    fig.suptitle("Bone 230 MeV | Centered finite differences + DST-I", fontsize=16, y=.98)
    fig.text(.5, .927,
             "11 x 11 and 21 x 21 angular grids | 2000 depth steps | 500 energy groups | 14 x 14 lateral cells",
             ha="center", fontsize=10, color="#465563")

    exported = [curves[11]["depth"]]
    headers = ["depth_cm"]
    for col, (component, reference_file, reference_column, title) in enumerate((
        ("primary", "idd_primary_output.txt", 1, "Primary (continuous score, loss term omitted)"),
        ("total", "idd_secondary_difference.txt", 3, "Total (primary + secondary)"),
    )):
        reference = np.loadtxt(REF / reference_file)
        fx, fy = reference[:, 0], normalized(reference[:, reference_column])
        peak_depth = fx[np.argmax(fy)]
        for row in range(2):
            ax = axes[row, col]
            ax.plot(fx, fy, color="#252525", ls="--", lw=1.7, label="FLUKA", zorder=3)
            for angle, color, linestyle in ((11, "#007f86", "-"), (21, "#d4551b", "-.")):
                curve = curves[angle]
                label = f"FD + DST-I {angle} x {angle}"
                ax.plot(curve["depth"], curve[component], color=color, ls=linestyle,
                        lw=1.8, label=label)
            ax.set(xlim=(0, 40) if row == 0 else (peak_depth - 1.5, peak_depth + 1.5),
                   ylim=(-.02, 1.06), xlabel="Depth (cm)", ylabel="Normalized IDD",
                   title=title if row == 0 else "Bragg peak and distal falloff")
            ax.grid(alpha=.23)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="upper right" if row == 0 else "lower left", fontsize=8, framealpha=.92)
            if row == 0:
                errors = "\n".join(
                    f"{angle} x {angle}: {curves[angle]['metrics'][component]['plateau_mae_pp']:.3f} pp"
                    for angle in (11, 21)
                )
                ax.text(.97, .66, "Plateau MAE\n" + errors, transform=ax.transAxes,
                        ha="right", va="top", fontsize=8, color="#465563", linespacing=1.5)
        exported.append(np.interp(curves[11]["depth"], fx, fy))
        headers.append(f"fluka_{component}_normalized_on_fd_depth")
        for angle in (11, 21):
            exported.append(curves[angle][component])
            headers.append(f"fd_dst_angle{angle}_{component}_normalized")

    fig.text(.075, .038,
             "Scoring matches the report: negative doses clipped to zero; each curve normalized to its own peak.\n"
             "Primary: primary_continuous. Total: primary_material + secondary_material. Plateau: 0 < depth < 6 cm (299 nodes).",
             fontsize=9, color="#465563", linespacing=1.6)
    stem = output / "idd_angle11_vs21"
    for extension in ("pdf", "png"):
        path = stem.with_suffix(f".{extension}")
        fig.savefig(path, dpi=180)
        print(path)
    plt.close(fig)
    csv_path = stem.with_suffix(".csv")
    np.savetxt(csv_path, np.column_stack(exported), delimiter=",", header=",".join(headers), comments="")
    print(csv_path)


if __name__ == "__main__":
    main()
