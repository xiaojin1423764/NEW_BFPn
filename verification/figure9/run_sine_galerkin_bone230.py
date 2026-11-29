"""Run the isolated sine Galerkin angle solver for bone 230 MeV."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "eq112_113_weak_reference_secondary"
OUT = BASE / "sine_galerkin_bone230"
REF = ROOT.parents[2] / "BFPn_GPU/fluka_inputs/paper_homogeneous/bone_230"
SOLVER = ROOT / "build-sine-galerkin/bfp_full_metric_solver"
OPERATORS = Path("/tmp/new-bfpn-sine-galerkin-angle")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized(values):
    positive = np.maximum(values, 0)
    maximum = positive.max()
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("nonfinite or nonpositive dose maximum")
    return positive / maximum


def proximal_p50(x, y):
    peak = int(np.argmax(y))
    for i in range(peak - 1, -1, -1):
        if y[i] <= 0.5 <= y[i + 1] and y[i] != y[i + 1]:
            return float(x[i] + (0.5 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    raise ValueError("FLUKA proximal P50 missing")


def score(folder):
    dose = np.genfromtxt(folder / "dose_components_audit.csv", delimiter=",", names=True)
    if len(dose) != 2000 or not all(np.isfinite(dose[k]).all() for k in dose.dtype.names):
        raise ValueError("dose audit has wrong length or nonfinite values")
    x = dose["depth_cm"]
    result = {}
    for mode, column, source in (
        ("primary", "primary_continuous", "idd_primary_output.txt"),
        ("total", None, "idd_secondary_difference.txt"),
    ):
        ref = np.loadtxt(REF / source)
        fx = ref[:, 0]
        fy = normalized(ref[:, 1 if mode == "primary" else 3])
        raw = dose[column] if column else dose["primary_material"] + dose["secondary_material"]
        y = normalized(raw)
        ref_on_x = np.interp(x, fx, fy)
        mask = (x > 0) & (x < min(6.0, proximal_p50(fx, fy))) & (ref_on_x > 0.1)
        difference_pp = 100 * (y[mask] - ref_on_x[mask])
        result[mode] = {
            "plateau_nodes": int(mask.sum()),
            "plateau_mae_pp": float(np.mean(np.abs(difference_pp))),
            "plateau_rmse_pp": float(np.sqrt(np.mean(difference_pp**2))),
            "raw_min": float(np.min(raw)),
            "raw_max": float(np.max(raw)),
        }
    return result


def run(angle):
    baseline = BASE / ("uv_four_case" if angle == 11 else "uv_four_case_angle21") / "bone230/run_manifest.json"
    command = json.loads(baseline.read_text())["command"]
    command[0] = str(SOLVER.resolve())
    output = OUT / f"angle{angle}"
    output.mkdir(parents=True, exist_ok=True)
    command[command.index("--output-dir") + 1] = str(output.resolve())
    uv_index = command.index("--uv-dose-depths")
    del command[uv_index:uv_index + 2]
    operator = OPERATORS / f"bone230_n{angle}.bin"
    environment = os.environ.copy()
    environment["BFPN_SINE_GALERKIN_ANGLE_FILE"] = str(operator)
    manifest = {
        "command": command,
        "angle_method": "tensor sine Galerkin angular diffusion; nodal energy, transport and dose",
        "baseline_manifest": str(baseline),
        "operator": str(operator),
        "operator_sha256": digest(operator),
        "binary_sha256": digest(SOLVER),
        "angle_source_sha256": digest("/tmp/new-bfpn-sine-galerkin-source/src/angle_diffusion.cu"),
        "precompute_source_sha256": digest(ROOT / "prepare_sine_galerkin_angle.py"),
        "started_unix": time.time(),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    status_path = output / "status.json"
    status_path.write_text(json.dumps({"complete": False, "started_unix": manifest["started_unix"]}, indent=2) + "\n")
    with (output / "run.log").open("w") as log:
        completed = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        status_path.write_text(json.dumps({"complete": False, "returncode": completed.returncode}, indent=2) + "\n")
        raise RuntimeError(f"angle {angle} solver returned {completed.returncode}")
    metrics = score(output)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    status_path.write_text(json.dumps({"complete": True, "finished_unix": time.time()}, indent=2) + "\n")
    print(json.dumps({"angle": angle, "metrics": metrics}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("angle", type=int, choices=(11, 21))
    run(parser.parse_args().angle)
