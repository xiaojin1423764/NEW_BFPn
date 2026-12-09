"""Controlled full bone230 runs with the FLUKA absolute stopping table."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from run_sine_galerkin_bone230 import BASE, ROOT, digest, score

PARENT = BASE / 'centered_fd_bone230'
OUT = PARENT / 'fluka_stopping'
SOURCE = Path('/tmp/new-bfpn-fluka-stopping-source')
SOLVER = ROOT / 'build-fluka-stopping/bfp_full_metric_solver'
TABLE = ROOT / 'fluka_unrestricted_stopping/paper_bone_230_primary_stopping001_PBONE_GETLET.csv'

def tree_hashes(folder):
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}

def run(angle, mode):
    original_manifest = PARENT / f'angle{angle}/full/run_manifest.json'
    old = json.loads(original_manifest.read_text())
    command = list(old['command'])
    command[0] = str((ROOT / 'build-centered-fd/bfp_full_metric_solver'
                      if mode == 'original-smoke' else SOLVER).resolve())
    use_table = mode in ('smoke', 'full')
    output = OUT / f'angle{angle}' / mode
    if (output / 'status.json').exists():
        raise RuntimeError(f'Output already has status; choose an unused mode directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    command[command.index('--output-dir') + 1] = str(output.resolve())
    if mode != 'full':
        command[1] = '10'
        for flag in ('--time', '--lx'):
            command[command.index(flag) + 1] = '0.2'
    if use_table:
        command += ['--stopping-table', str(TABLE.resolve())]
    operator = Path('/tmp/new-bfpn-centered-fd-angle') / f'bone230_n{angle}.bin'
    if digest(operator) != old['operator_sha256']:
        raise RuntimeError('Regenerated angular operator differs from baseline')
    environment = os.environ.copy()
    environment['BFPN_CENTERED_FD_ANGLE_FILE'] = str(operator)
    environment['OPENBLAS_NUM_THREADS'] = '1'
    manifest = {
        'command': command,
        'baseline_manifest': str(original_manifest),
        'baseline_manifest_sha256': digest(original_manifest),
        'scope': 'S(E) alone replaced for primary AND secondary; same T, loss, source, angle and scoring',
        'mode': mode, 'angle': angle,
        'operator': str(operator), 'operator_sha256': digest(operator),
        'binary_sha256': digest(command[0]),
        'stopping_table': str(TABLE.resolve()) if use_table else None,
        'stopping_table_sha256': digest(TABLE) if use_table else None,
        'source_files_sha256': tree_hashes(SOURCE / 'src') if mode != 'original-smoke' else None,
        'source_include_sha256': tree_hashes(SOURCE / 'include') if mode != 'original-smoke' else None,
        'source_patches_sha256': ({name: digest(ROOT / name) for name in
                                   ('centered_fd_angle.patch', 'fluka_stopping_table.patch')}
                                  if mode != 'original-smoke' else None),
        'started_unix': time.time(),
    }
    for flag in ('--data', '--secondary-data'):
        path = Path(command[command.index(flag) + 1])
        manifest[flag.lstrip('-') + '_sha256'] = tree_hashes(path)
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    status = output / 'status.json'
    status.write_text(json.dumps({'complete': False, 'started_unix': manifest['started_unix']}))
    with (output / 'run.log').open('w') as log:
        process = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        status.write_text(json.dumps({'complete': False, 'returncode': process.returncode}))
        raise RuntimeError(f'{angle=} {mode=} solver returned {process.returncode}; see {output}/run.log')
    dose = np.genfromtxt(output / 'dose_components_audit.csv', delimiter=',', names=True)
    expected = 2000 if mode == 'full' else 10
    if len(dose) != expected or not all(np.isfinite(dose[k]).all() for k in dose.dtype.names):
        raise RuntimeError('Incomplete or nonfinite dose audit')
    table_error = None
    if use_table:
        table = np.genfromtxt(TABLE, delimiter=',', names=True)
        faces = np.genfromtxt(output / 'stopping_faces_audit.csv', delimiter=',', names=True)
        expected_s = np.interp(faces['energy_MeV'], table['energy_MeV'], table['stopping_MeV_per_cm'])
        np.testing.assert_allclose(faces['primary_stopping_MeV_per_cm'], expected_s, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(faces['primary_stopping_MeV_per_cm'], faces['secondary_stopping_MeV_per_cm'])
        table_error = float(np.max(np.abs(expected_s - faces['primary_stopping_MeV_per_cm'])))
    metrics = score(output) if mode == 'full' else None
    if metrics is not None:
        (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    result = {'complete': True, 'finished_unix': time.time(),
              'seconds': time.time() - manifest['started_unix'],
              'finite_dose_audit_rows': len(dose),
              'max_stopping_face_error_MeV_per_cm': table_error}
    status.write_text(json.dumps(result, indent=2))
    print(json.dumps({'angle': angle, 'mode': mode, 'status': result, 'metrics': metrics}), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('angle', type=int, choices=(11, 21))
    parser.add_argument('--mode', choices=('smoke', 'full', 'baseline-smoke', 'original-smoke'), default='full')
    args = parser.parse_args()
    run(args.angle, args.mode)
