"""Run bone230 with BFPn_GPU's centered-difference DST-I angular step."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from run_sine_galerkin_bone230 import BASE, ROOT, digest, score


SOLVER = ROOT / 'build-centered-fd/bfp_full_metric_solver'
OPERATORS = Path('/tmp/new-bfpn-centered-fd-angle')
OUT = BASE / 'centered_fd_bone230'


def run(angle, smoke=False):
    baseline = BASE / ('uv_four_case' if angle == 11 else 'uv_four_case_angle21') / 'bone230/run_manifest.json'
    command = json.loads(baseline.read_text())['command']
    command[0] = str(SOLVER.resolve())
    output = OUT / f'angle{angle}' / ('smoke' if smoke else 'full')
    output.mkdir(parents=True, exist_ok=True)
    command[command.index('--output-dir') + 1] = str(output.resolve())
    uv_index = command.index('--uv-dose-depths')
    del command[uv_index:uv_index + 2]
    if smoke:
        command[1] = '10'
        command[command.index('--time') + 1] = '0.2'
        command[command.index('--lx') + 1] = '0.2'
    operator = OPERATORS / f'bone230_n{angle}.bin'
    environment = os.environ.copy()
    environment['BFPN_CENTERED_FD_ANGLE_FILE'] = str(operator)
    manifest = {
        'command': command,
        'angle_method': 'BFPn_GPU 5-point centered Laplacian, DST-I, Crank-Nicolson',
        'scope': 'angular step only; other baseline paths fixed',
        'baseline_manifest': str(baseline),
        'operator': str(operator),
        'operator_sha256': digest(operator),
        'binary_sha256': digest(SOLVER),
        'angle_source_sha256': digest('/tmp/new-bfpn-centered-fd-source/src/angle_diffusion.cu'),
        'precompute_source_sha256': digest(ROOT / 'prepare_centered_fd_angle.py'),
        'started_unix': time.time(),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    status = output / 'status.json'
    status.write_text(json.dumps({'complete': False, 'started_unix': manifest['started_unix']}, indent=2) + '\n')
    with (output / 'run.log').open('w') as log:
        process = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        status.write_text(json.dumps({'complete': False, 'returncode': process.returncode}, indent=2) + '\n')
        raise RuntimeError(f'angle {angle} solver returned {process.returncode}')
    metrics = None if smoke else score(output)
    if metrics is not None:
        (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    status.write_text(json.dumps({'complete': True, 'finished_unix': time.time()}, indent=2) + '\n')
    print(json.dumps({'angle': angle, 'smoke': smoke, 'metrics': metrics}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('angle', type=int, choices=(11, 21))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.angle, args.smoke)
