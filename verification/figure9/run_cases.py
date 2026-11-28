"""Run the archived NEW-BFPn source with material tables from BFPn_GPU.

These are reconstruction settings from the archived logs, not an assertion
that the missing November target provenance has been recovered.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parents[2] / "BFPn_GPU"
parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--angle", type=int, choices=[11, 21], default=11)
parser.add_argument("--case", choices=["water100", "water230", "bone100", "bone230"])
args = parser.parse_args()
libs = ROOT / "venv/lib/python3.12/site-packages/nvidia"
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ":".join(str(p) for p in libs.glob("*/lib")) + ":" + env.get("LD_LIBRARY_PATH", "")
env["OMP_NUM_THREADS"] = "4"
cases = [args.case] if args.case else ["water100", "water230", "bone100", "bone230"]
for case in cases:
    material = "water" if case.startswith("water") else "bone"
    energy = 100 if case.endswith("100") else 230
    data = REFERENCE / "BFPn_CPU_Solver" / material
    folder = "smoke" if args.smoke else "runs"
    if args.angle != 11:
        folder += f"_angle{args.angle}"
    output = ROOT / folder / case
    output.mkdir(parents=True, exist_ok=True)
    command = [str(ROOT / "build-local/bfp_full_metric_solver"), "2" if args.smoke else "2000",
               "--ny", "10", "--nz", "10", "--ng", "500", "--nmu", str(args.angle), "--nom", str(args.angle),
               "--time", "0.04" if args.smoke else "40", "--lx", "40",
               "--ly", "1", "--lz", "1", "--lu", "1", "--lv", "1",
               "--sigma-e", "1", "--sigma-yz", "0.1", "--energy-min", "1",
               "--energy", str(energy), "--material", material, "--data", str(data),
               "--energy-model", "eq15", "--eq15-straggling", "--paper-strict",
               "--cache-strict-energy-factors", "--no-cross-section-calibration",
               "--no-bone-stopping-correction", "--no-bone-straggling-correction",
               "--no-spatial-clipping", "--secondary-eq24-formula",
               "--total-primary-exclude-loss", "--profile-steps", "--output-dir", str(output)]
    if energy == 230:
        command.append("--primary-dose-exclude-loss")
    inputs = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in data.glob("*.txt")}
    source = ROOT.parents[1] / "docs/projected_boltzmann/solver/cuda/build-integrated/generated_bfp_solver"
    source_hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for folder in ("src", "include") for p in (source / folder).glob("*") if p.is_file()}
    (output / "run_manifest.json").write_text(json.dumps({"command": command, "inputs_sha256": inputs,
        "source_sha256": source_hashes,
        "binary_sha256": hashlib.sha256(Path(command[0]).read_bytes()).hexdigest(),
        "provenance_note": "Reconstructed from supplied logs; November target sources.json is absent."}, indent=2))
    print("Running", case, "smoke" if args.smoke else "full", flush=True)
    with (output / "run.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("Completed", case, flush=True)
