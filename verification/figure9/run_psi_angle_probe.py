"""Measure integrated psi1/psi2 on controlled bone230 angular grids."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from prepare_centered_fd_angle import build
from verify_bone_baseline import LOCK, ROOT, RUNS, sha256, snapshot


OUT = ROOT / 'psi_angle_convergence/bone230_fluka_S'


def run(angle):
    if snapshot() != json.loads(LOCK.read_text()):
        raise RuntimeError('Bone baseline verification failed')
    baseline = RUNS['bone230_angle11'][2]
    old = json.loads((baseline / 'run_manifest.json').read_text())
    command = list(old['command'])
    folder = OUT / f'angle{angle}'
    if folder.exists():
        raise RuntimeError(f'Output already exists: {folder}')
    operator = Path('/tmp/new-bfpn-centered-fd-angle') / f'bone230_n{angle}.bin'
    if angle == 5 and not operator.exists():
        build(angle, operator)
    if angle == 5 and sha256(operator) != 'a0b05806c687e18d4274df4fd9ea2c9d69fdea8c340f66250465f0f61a79710c':
        raise RuntimeError(f'Angular operator changed: {operator}')
    if angle in (11, 21):
        reference_operator = (ROOT / 'eq112_113_weak_reference_secondary/'
                              'centered_fd_bone230/fluka_stopping' /
                              f'angle{angle}/full/run_manifest.json')
        expected = json.loads(reference_operator.read_text())['operator_sha256']
        if sha256(operator) != expected:
            raise RuntimeError(f'Angular operator changed: {operator}')
    command[1] = '500'
    for flag, value in (('--time', '10'), ('--lx', '10'),
                        ('--nmu', str(angle)), ('--nom', str(angle)),
                        ('--output-dir', str(folder.resolve()))):
        command[command.index(flag) + 1] = value
    command.append('--save-energy-moments')
    folder.mkdir(parents=True)
    started = time.time()
    (folder / 'run_manifest.json').write_text(json.dumps({
        'case': 'bone230', 'angle': angle, 'depth_cm': 10, 'steps': 500,
        'command': command, 'operator': str(operator),
        'operator_sha256': sha256(operator), 'binary_sha256': sha256(command[0]),
        'stopping_table_sha256': old['stopping_table_sha256'],
        'baseline_lock_sha256': sha256(LOCK),
        'baseline_manifest_sha256': sha256(baseline / 'run_manifest.json'),
        'started_unix': started,
    }, indent=2))
    status = folder / 'status.json'
    status.write_text(json.dumps({'complete': False, 'started_unix': started}, indent=2))
    env = os.environ.copy()
    env['BFPN_CENTERED_FD_ANGLE_FILE'] = str(operator)
    env['OPENBLAS_NUM_THREADS'] = '1'
    with (folder / 'run.log').open('w') as log:
        process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        status.write_text(json.dumps({'complete': False, 'returncode': process.returncode}, indent=2))
        raise RuntimeError(f'Solver failed: {folder / "run.log"}')
    moments = np.loadtxt(folder / 'energy_moments.txt')
    if moments.shape != (500 * 500, 5) or not np.isfinite(moments).all():
        raise RuntimeError(f'Invalid psi moments: {folder}')
    if not np.array_equal(moments[:, 2].reshape(500, 500),
                          np.broadcast_to(np.arange(500), (500, 500))):
        raise RuntimeError('Energy group order changed')
    if not np.isclose(moments[-1, 1], 10, atol=1e-10):
        raise RuntimeError('Run did not reach 10 cm')
    status.write_text(json.dumps({'complete': True, 'rows': len(moments),
                                  'seconds': time.time() - started,
                                  'energy_moments_sha256': sha256(folder / 'energy_moments.txt')}, indent=2))
    print(json.dumps({'angle': angle, 'status': json.loads(status.read_text())}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('angle', type=int, choices=(5, 11, 21))
    run(parser.parse_args().angle)
