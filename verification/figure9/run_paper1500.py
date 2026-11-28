"""Recompute four homogeneous cases with paper geometry and user-selected grids."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
REFERENCE = REPO.parent / "BFPn_GPU"
CASES = ["water100", "water230", "bone100", "bone230"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--case", choices=CASES)
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--nx", type=int, default=1500)
parser.add_argument("--ny", type=int, default=10)
parser.add_argument("--angle", type=int, default=11)
parser.add_argument("--energy", choices=["100", "230"])
parser.add_argument("--output", type=Path, default=ROOT / "paper1500")
args = parser.parse_args()
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ":".join(str(p) for p in (ROOT / "venv/lib/python3.12/site-packages/nvidia").glob("*/lib")) + ":" + env.get("LD_LIBRARY_PATH", "")
env["OMP_NUM_THREADS"] = "4"
source = ROOT / "paper-source"
source_hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for folder in ["src", "include"] for p in (source / folder).glob("*") if p.is_file()}
cases = [args.case] if args.case else [c for c in CASES if not args.energy or c.endswith(args.energy)]
for case in cases:
    material = "water" if case.startswith("water") else "bone"
    energy = "100" if case.endswith("100") else "230"
    data = REFERENCE / "BFPn_CPU_Solver" / material
    output = args.output.resolve() / ("smoke" if args.smoke else "") / case
    output.mkdir(parents=True, exist_ok=True)
    command = [str(ROOT / "build-paper/bfp_full_metric_solver"), str(args.nx),
               "--ny", str(args.ny), "--nz", str(args.ny), "--ng", "500", "--nmu", str(args.angle), "--nom", str(args.angle),
               "--time", str(2 * 40 / args.nx) if args.smoke else "40",
               "--lx", "40", "--ly", "8", "--lz", "8", "--lu", "2", "--lv", "2",
               "--sigma-e", "1", "--sigma-yz", "0.3", "--energy-min", "1",
               "--energy", energy, "--material", material, "--data", str(data),
               "--energy-model", "eq15", "--eq15-straggling", "--paper-strict",
               "--normalize-initial-mass", "--trapezoidal-yz",
               "--cache-strict-energy-factors", "--no-cross-section-calibration",
               "--no-bone-stopping-correction", "--no-bone-straggling-correction",
               "--no-spatial-clipping", "--profile-steps", "--output-dir", str(output)]
    manifest = {"command": command, "inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in data.glob("*.txt")},
                "source_sha256": source_hashes,
                "binary_sha256": hashlib.sha256(Path(command[0]).read_bytes()).hexdigest(),
                "paper_sha256": hashlib.sha256((REFERENCE / "2504.00340v1.pdf").read_bytes()).hexdigest(),
                "user_grids": {"nx": args.nx, "ny": args.ny, "nz": args.ny, "ng": 500, "nmu": args.angle, "nom": args.angle},
                "scoring": "Material I primary/total in normal outputs. Additional source-energy and continuous-primary diagnostics share the same transported states.",
                "note": "Retains full projected model, not the paper's small-angle DST. Empirical bone correction multipliers disabled. Transverse grid is user-selected, not the paper's 80x80."}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Running", case, "smoke" if args.smoke else "full", flush=True)
    with (output / "run.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("Completed", case, flush=True)
