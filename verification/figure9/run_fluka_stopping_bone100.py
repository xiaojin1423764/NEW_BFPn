"""Run bone100 at 11x11 centered FD with original or FLUKA stopping."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from run_sine_galerkin_bone230 import BASE, ROOT, digest

PARENT = BASE / 'centered_fd_bone100'
BASELINE = BASE / 'uv_four_case/bone100/run_manifest.json'
SOLVER = ROOT / 'build-fluka-stopping-bone100/bfp_full_metric_solver'
OPERATOR = Path('/tmp/new-bfpn-centered-fd-angle/bone100_n11.bin')
TABLE = ROOT / 'fluka_unrestricted_stopping/paper_bone_230_primary_stopping001_PBONE_GETLET.csv'
EXPECTED_OPERATOR = 'ccbf8b0386133154c8f5e1a6cc35a3d2959655f711d8741f9ef3bd57ef35627f'
EXPECTED_BINARY = 'a895862d5367afb1cda85628599112dbfb3720089a628ab3077d2f8a4e1abc22'

def file_hashes(folder):
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.glob('*.txt'))}

def run(mode):
    if digest(OPERATOR) != EXPECTED_OPERATOR or digest(SOLVER) != EXPECTED_BINARY:
        raise RuntimeError('Angular operator or solver differs from the validated build')
    if mode == 'fluka_S' and digest(TABLE) != '0552e6e643a3bfca794621b90fdb1c8bfb84a5e332907b1eac31665929d859d1':
        raise RuntimeError('FLUKA stopping table hash changed')
    command = list(json.loads(BASELINE.read_text())['command'])
    command[0] = str(SOLVER.resolve())
    folder = PARENT / 'angle11' / mode
    if (folder / 'status.json').exists():
        raise RuntimeError(f'Refusing to overwrite {folder}')
    folder.mkdir(parents=True, exist_ok=True)
    command[command.index('--output-dir') + 1] = str(folder.resolve())
    if mode == 'fluka_S':
        command += ['--stopping-table', str(TABLE.resolve())]
    env = os.environ.copy()
    env['BFPN_CENTERED_FD_ANGLE_FILE'] = str(OPERATOR)
    manifest = {
        'case': 'bone100', 'mode': mode, 'angle': 11,
        'scope': 'Only S(E) changes between these two centered-FD runs; same PBONE material as bone230.',
        'command': command,
        'baseline_manifest': str(BASELINE),
        'baseline_manifest_sha256': digest(BASELINE),
        'operator': str(OPERATOR), 'operator_sha256': digest(OPERATOR),
        'binary_sha256': digest(SOLVER),
        'stopping_table': str(TABLE) if mode == 'fluka_S' else None,
        'stopping_table_sha256': digest(TABLE) if mode == 'fluka_S' else None,
        'primary_data_sha256': file_hashes(Path(command[command.index('--data') + 1])),
        'secondary_data_sha256': file_hashes(Path(command[command.index('--secondary-data') + 1])),
        'centered_fd_patch_sha256': digest(ROOT / 'centered_fd_angle.patch'),
        'fluka_stopping_patch_sha256': digest(ROOT / 'fluka_stopping_table.patch'),
        'bone100_dt_patch_sha256': digest(ROOT / 'centered_fd_bone100_dt.patch'),
        'started_unix': time.time(),
    }
    (folder / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    status_file = folder / 'status.json'
    status_file.write_text(json.dumps({'complete': False, 'started_unix': manifest['started_unix']}))
    with (folder / 'run.log').open('w') as log:
        process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        status_file.write_text(json.dumps({'complete': False, 'returncode': process.returncode}))
        raise RuntimeError(f'{mode} solver failed; see {folder}/run.log')
    d = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
    if len(d) != 2000 or not all(np.isfinite(d[name]).all() for name in d.dtype.names):
        raise RuntimeError(f'{mode} dose audit incomplete or nonfinite')
    if d['depth_cm'][-1] != 10:
        raise RuntimeError('Run did not reach 10 cm')
    table_error = None
    if mode == 'fluka_S':
        source = np.genfromtxt(TABLE, delimiter=',', names=True)
        used = np.genfromtxt(folder / 'stopping_faces_audit.csv', delimiter=',', names=True)
        expected = np.interp(used['energy_MeV'], source['energy_MeV'], source['stopping_MeV_per_cm'])
        np.testing.assert_allclose(used['primary_stopping_MeV_per_cm'], expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(used['primary_stopping_MeV_per_cm'],
                                      used['secondary_stopping_MeV_per_cm'])
        table_error = float(np.max(np.abs(used['primary_stopping_MeV_per_cm'] - expected)))
    result = {'complete': True, 'seconds': time.time() - manifest['started_unix'],
              'finite_dose_audit_rows': len(d),
              'max_stopping_face_error_MeV_per_cm': table_error}
    status_file.write_text(json.dumps(result, indent=2))
    print(json.dumps({'mode': mode, **result}), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('original_S', 'fluka_S'))
    run(parser.parse_args().mode)
