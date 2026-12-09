"""Run bone230 Eq.25 angular convergence diagnostic at 11/21/41 nodes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from verify_bone_baseline import LOCK, ROOT, RUNS, sha256, snapshot


BASE = ROOT / 'psi_angle_order/bone230_fluka_S'
SOLVER = ROOT / 'build-psi-angle-order/bfp_full_metric_solver'
OPERATORS = Path('/tmp/new-bfpn-psi-order-angle')


def run(angle, steps, lateral):
    if snapshot() != json.loads(LOCK.read_text()):
        raise RuntimeError('Bone baseline verification failed')
    old_folder = RUNS['bone230_angle11'][2]
    old = json.loads((old_folder / 'run_manifest.json').read_text())
    command = list(old['command'])
    output = BASE / f'n{angle}_ny{lateral}_steps{steps}'
    if output.exists():
        raise RuntimeError(f'Output exists: {output}')
    if not SOLVER.is_file():
        raise RuntimeError(f'Missing diagnostic solver: {SOLVER}')
    operator = OPERATORS / f'bone230_n{angle}.bin'
    if not operator.is_file():
        raise RuntimeError(f'Missing compact operator: {operator}')
    command[0] = str(SOLVER.resolve())
    command[1] = str(steps)
    for flag, value in (('--ny', str(lateral)), ('--nz', str(lateral)),
                        ('--nmu', str(angle)), ('--nom', str(angle)),
                        ('--time', str(0.02 * steps)), ('--lx', str(0.02 * steps)),
                        ('--output-dir', str(output.resolve()))):
        command[command.index(flag) + 1] = value
    command.append('--save-energy-moments')
    output.mkdir(parents=True)
    started = time.time()
    manifest = {
        'angle': angle, 'lateral': lateral, 'steps': steps,
        'method': 'paper Eq.(25), unweighted dydzdudv integral, primary+secondary',
        'command': command, 'operator': str(operator),
        'operator_sha256': sha256(operator), 'binary_sha256': sha256(SOLVER),
        'baseline_lock_sha256': sha256(LOCK),
        'baseline_manifest_sha256': sha256(old_folder / 'run_manifest.json'),
        'stopping_table_sha256': old['stopping_table_sha256'],
        'started_unix': started,
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    status_file = output / 'status.json'
    status_file.write_text(json.dumps({'complete': False, 'started_unix': started}, indent=2))
    env = os.environ.copy()
    env['BFPN_CENTERED_FD_ANGLE_FILE'] = str(operator)
    env['OPENBLAS_NUM_THREADS'] = '1'
    with (output / 'run.log').open('w') as log:
        process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        status_file.write_text(json.dumps({'complete': False, 'returncode': process.returncode}, indent=2))
        raise RuntimeError(f'Solver failed: {output / "run.log"}')
    moments = np.loadtxt(output / 'energy_moments.txt')
    if moments.shape != (steps * 500, 5) or not np.isfinite(moments).all():
        raise RuntimeError('Invalid Eq.25 moment output')
    if not np.isclose(moments[-1, 1], 0.02 * steps, atol=1e-10):
        raise RuntimeError('Wrong final depth')
    status = {'complete': True, 'moments_rows': len(moments),
              'moments_sha256': sha256(output / 'energy_moments.txt'),
              'seconds': time.time() - started}
    status_file.write_text(json.dumps(status, indent=2))
    print(json.dumps({'output': str(output), **status}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('angle', type=int, choices=(11, 21, 41))
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--lateral', type=int, default=8)
    args = parser.parse_args()
    if args.steps <= 0 or args.lateral <= 0:
        parser.error('Steps and lateral cells must be positive')
    run(args.angle, args.steps, args.lateral)
