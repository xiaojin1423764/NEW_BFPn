"""Create an isolated solver source tree with the centered-FD angle step."""

import argparse
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = ROOT / 'uv-source'
    output = args.output.resolve()
    if output.exists():
        parser.error(f'output already exists: {output}')
    shutil.copytree(source, output)
    subprocess.run(['patch', '-p0', '-i', str(ROOT / 'centered_fd_angle.patch')],
                   cwd=output, check=True)
    print(output)
