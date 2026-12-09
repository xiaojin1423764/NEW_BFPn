"""Run full water100/230 with DST-I and FLUKA PWATER stopping, 2000/500/11."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from prepare_water_dst_angle import BASE, ROOT

SOLVER = ROOT / 'build-water-dst/bfp_full_metric_solver'
TABLE = ROOT / 'fluka_unrestricted_stopping/water/paper_water_230_stopping001_PWATER_GETLET.csv'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run(energy, smoke=False):
    original = ROOT / f'eq112_113_weak_reference_secondary/uv_four_case/water{energy}/run_manifest.json'
    old = json.loads(original.read_text())
    operator = BASE / f'operators/water{energy}_n11.bin'
    metadata = json.loads(operator.with_suffix('.json').read_text())
    length = 10 if energy == 100 else 40
    dt = length / 2000
    assert metadata['material'] == 'water' and metadata['n'] == 11 and metadata['ng'] == 500
    assert metadata['density_g_per_cm3'] == 1 and metadata['dt_cm'] == dt
    if digest(TABLE) != '684d29dd5e90c61dc1a6aa86febc35fd8fa930b18106cb71983bec84b9131887':
        raise RuntimeError('PWATER stopping table changed')
    output = BASE / f'water{energy}/angle11' / ('smoke' if smoke else 'fluka_S')
    output.mkdir(parents=True, exist_ok=False)
    command = list(old['command'])
    command[0] = str(SOLVER)
    steps = 10 if smoke else 2000
    command[1] = str(steps)
    for flag, value in (('--time', dt * steps), ('--lx', dt * steps),
                        ('--ny', 14), ('--nz', 14), ('--ng', 500),
                        ('--nmu', 11), ('--nom', 11), ('--output-dir', output)):
        command[command.index(flag) + 1] = str(value)
    if '--uv-dose-depths' in command:
        index = command.index('--uv-dose-depths')
        del command[index:index + 2]
    command += ['--stopping-table', str(TABLE)]
    for path, expected in old.get('inputs_sha256', {}).items():
        if digest(path) != expected:
            raise RuntimeError(f'Baseline input changed: {path}')
    env = os.environ.copy()
    env.update(BFPN_CENTERED_FD_ANGLE_FILE=str(operator),
               BFPN_CENTERED_FD_DT=str(dt), OPENBLAS_NUM_THREADS='1')
    started = time.time()
    manifest = {'case': f'water{energy}', 'command': command,
                'grid': {'nx': steps, 'ny': 14, 'nz': 14, 'ng': 500, 'nmu': 11, 'nom': 11},
                'angular_method': metadata['method'], 'operator_metadata': metadata,
                'operator': str(operator), 'operator_sha256': digest(operator),
                'operator_metadata_sha256': digest(operator.with_suffix('.json')),
                'binary_sha256': digest(SOLVER), 'stopping_table': str(TABLE),
                'stopping_table_sha256': digest(TABLE), 'started_unix': started,
                'baseline_manifest': str(original), 'baseline_manifest_sha256': digest(original),
                'inputs_sha256': old.get('inputs_sha256', {}),
                'source_files_sha256': {str(p.relative_to('/tmp/new-bfpn-water-dst-source')): digest(p)
                                        for sub in ('src', 'include')
                                        for p in sorted((Path('/tmp/new-bfpn-water-dst-source') / sub).rglob('*'))
                                        if p.is_file() and p.suffix in ('.cu', '.cuh', '.hpp', '.h')},
                'patches_sha256': {name: digest(ROOT / name) for name in
                                  ('centered_fd_angle.patch', 'fluka_stopping_table.patch', 'centered_fd_water.patch')},
                'scope': 'DST angular operator with water scattering; FLUKA PWATER S for both primary and secondary; original T, loss, weak source and scores.'}
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    status = output / 'status.json'
    status.write_text(json.dumps({'complete': False, 'started_unix': started}))
    with (output / 'run.log').open('w') as log:
        process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        status.write_text(json.dumps({'complete': False, 'returncode': process.returncode}))
        raise RuntimeError(f'Solver failed: {output}/run.log')
    d = np.genfromtxt(output / 'dose_components_audit.csv', delimiter=',', names=True)
    assert len(d) == steps and all(np.isfinite(d[name]).all() for name in d.dtype.names)
    np.testing.assert_allclose(d['depth_cm'][-1], dt * steps, rtol=0, atol=1e-10)
    np.testing.assert_allclose(d['primary_material'] + d['secondary_material'],
                               np.loadtxt(output / 'idd_total_output.txt')[:, 1], rtol=0, atol=1e-10)
    source = np.genfromtxt(TABLE, delimiter=',', names=True)
    used = np.genfromtxt(output / 'stopping_faces_audit.csv', delimiter=',', names=True)
    assert len(used) == 501
    expected = np.interp(used['energy_MeV'], source['energy_MeV'], source['stopping_MeV_per_cm'])
    np.testing.assert_allclose(used['primary_stopping_MeV_per_cm'], expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(used['primary_stopping_MeV_per_cm'], used['secondary_stopping_MeV_per_cm'])
    log = (output / 'run.log').read_text()
    if 'CENTERED_FD_DST loaded grid=11x11' not in log:
        raise RuntimeError('Missing DST operator load confirmation')
    result = {'complete': True, 'seconds': time.time() - started,
              'finite_dose_audit_rows': len(d), 'final_depth_cm': float(d['depth_cm'][-1]),
              'max_stopping_face_error_MeV_per_cm': float(np.max(np.abs(expected - used['primary_stopping_MeV_per_cm'])))}
    status.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'output': str(output), **result}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('energy', type=int, choices=(100, 230))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.energy, args.smoke)
