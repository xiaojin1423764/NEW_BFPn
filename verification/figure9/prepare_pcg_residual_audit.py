"""Create a separate solver source with true PCG residual instrumentation."""
import argparse
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--no-breakdown-floor', action='store_true')
args = parser.parse_args()
source = ROOT / 'uv-source'
destination = Path('/tmp/new-bfpn-pcg-no-floor-source' if args.no_breakdown_floor
                   else '/tmp/new-bfpn-pcg-audit-source')
patch = ROOT / 'pcg_residual_audit.patch'
if destination.exists():
    raise SystemExit(f'Refusing to overwrite {destination}')
shutil.copytree(source, destination)
subprocess.run(['patch', '-p1', '-d', str(destination), '-i', str(patch)], check=True)
if args.no_breakdown_floor:
    angle = destination / 'src/angle_diffusion.cu'
    text = angle.read_text()
    old = 'constexpr double kBreakdownTolerance = 1.0e-30;'
    assert text.count(old) == 1
    angle.write_text(text.replace(old, 'constexpr double kBreakdownTolerance = 0.0;'))
print(destination)
