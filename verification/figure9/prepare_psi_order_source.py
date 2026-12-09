"""Build an isolated source tree for bone230 Eq.25 angular refinement."""

import argparse
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f'Output exists: {output}')
    shutil.copytree(ROOT / 'uv-source', output)
    for name in ('centered_fd_angle.patch', 'fluka_stopping_table.patch',
                 'psi_angle_order.patch'):
        subprocess.run(['patch', '-p0', '-i', str(ROOT / name)], cwd=output, check=True)
    print(output)
