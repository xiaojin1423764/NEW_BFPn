"""Create isolated full-metric sine Galerkin and FLUKA stopping source."""
import argparse
from pathlib import Path
import shutil
import subprocess
ROOT = Path(__file__).resolve().parent
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', action='store_true', help='Allow validated per-case density and depth step')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f'Output exists: {output}')
    shutil.copytree(ROOT / 'uv-source', output)
    for patch in ('full_metric_sine_angle.patch', 'fluka_stopping_table.patch'):
        subprocess.run(['patch', '--batch', '-p0', '-i', str(ROOT / patch)], cwd=output, check=True)
    if args.cases:
        subprocess.run(['patch', '--batch', '-p0', '-i', str(ROOT / 'full_metric_sine_cases.patch')], cwd=output, check=True)
    print(output)
