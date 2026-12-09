"""Create an isolated centered-FD solver with an absolute stopping table."""
import argparse
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--bone100', action='store_true',
                        help='Apply the 0.005 cm centered-FD operator guard for bone100')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f'output already exists: {output}')
    shutil.copytree(ROOT / 'uv-source', output)
    patches = ['centered_fd_angle.patch', 'fluka_stopping_table.patch']
    if args.bone100:
        patches.append('centered_fd_bone100_dt.patch')
    for patch in patches:
        subprocess.run(['patch', '-p0', '-i', str(ROOT / patch)], cwd=output, check=True)
    print(output)
