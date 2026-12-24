#!/usr/bin/env python3
"""Replay the archived sigma101 sphere runs with an additional dose scorer."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from run_sigma101_mirror import CASES, DEFAULT_WORK, HERE, ROOT, SIDES, digest, write


OUTPUT = DEFAULT_WORK.with_name(DEFAULT_WORK.name+'-primary-loss-once')
MATERIALS = ('water100', 'bone230')
PLANE_FILE = 'sphere_dose_primary_loss_once_planes.csv'
SCORER_FLAG = 'BFPN_SPHERE_PRIMARY_LOSS_ONCE'


def verify_mirror(original):
    errors = {}
    reflection = np.diag([1., -1., 1.])
    for incidence, (left, right) in CASES.items():
        np.testing.assert_allclose(reflection@left.source, right.source, rtol=0, atol=1e-13)
        np.testing.assert_allclose(reflection@left.rotation@reflection, right.rotation, rtol=0, atol=1e-13)
        for material in MATERIALS:
            cases = original/material/'gpu'/incidence
            configs = []
            for side in SIDES:
                manifest = json.loads((cases/side/incidence/'run_manifest.json').read_text())
                command = manifest['command'].copy()
                command[command.index('--output-dir')+1] = None
                env = {key:value for key,value in manifest['environment'].items()
                       if key not in ('BFPN_SPHERE_SOURCE_DEG','BFPN_SPHERE_TILT_DEG')}
                configs.append((command, env, manifest['inputs_sha256']))
            if configs[0] != configs[1]:
                raise ValueError(f'Mirror beams do not share the same physics inputs: {cases}')
            scores = {}
            for channel in ('beam_primary','total'):
                values = np.loadtxt(cases/f'double_{channel}.csv', delimiter=',', skiprows=1, usecols=(3,4))
                error = np.max(np.abs(values[:,0]-values[:,1]))/values.max()
                if not np.isfinite(error) or error > 1e-7:
                    raise ValueError(f'Mirror IDDs disagree in {cases}: {channel}, {error}')
                scores[channel] = float(error)
            errors[f'{material}/{incidence}'] = scores
    return errors


def build(original, out):
    source = out/'cuda/source'
    if not source.exists():
        shutil.copytree(original/'cuda/source', source)
    solver = source/'src/bfpm_solver.cu'
    previous = (original/'cuda/source/src/bfpm_solver.cu').read_text()
    marker = 'void BFPnSolver::saveSphereDose(double depth) {'
    before, found, _ = previous.partition(marker)
    _, new_marker, after = (HERE/'sphere_methods.inc').read_text().partition(marker)
    if not found or not new_marker:
        raise ValueError('Cannot locate archived sphere scorer')
    updated = before+new_marker+after
    # The joint 101 source matrix is indexed on the solver's actual UV grid.
    # Permit wider projective charts while retaining the same angular order.
    for old, new in (
        ('std::abs(grid.du-2./(grid.Nmu+1))>1.e-12',
         'std::abs(grid.du-grid.Lu/(grid.Nmu+1))>1.e-12'),
        ('std::abs(grid.dv-2./(grid.Nom+1))>1.e-12',
         'std::abs(grid.dv-grid.Lv/(grid.Nom+1))>1.e-12'),
    ):
        if updated.count(old) != 1:
            raise ValueError(f'Expected one standard joint-chart constraint: {old}')
        updated = updated.replace(old,new,1)
    if solver.read_text() != updated:
        solver.write_text(updated)
    folder = out/'cuda/build'
    subprocess.run(['cmake', '-S', str(ROOT/'verification/figure9'), '-B', str(folder),
                    f'-DSOURCE={source}', '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc',
                    '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp -lineinfo'], check=True)
    subprocess.run(['cmake', '--build', str(folder), '--target', 'bfp_full_metric_solver', '-j', '2'], check=True)
    return folder/'bfp_full_metric_solver'


def replay(original, folder, binary):
    previous = json.loads((original/'run_manifest.json').read_text())
    if previous['status'] != 'complete' or digest(Path(previous['command'][0])) != previous['binary_sha256']:
        raise ValueError(f'Unverified original run: {original}')
    for name, checksum in previous['inputs_sha256'].items():
        if digest(Path(name)) != checksum:
            raise ValueError(f'Input changed since original run: {name}')
    command = [str(binary), *previous['command'][1:]]
    command[command.index('--output-dir')+1] = str(folder)
    environment = {**previous['environment'], SCORER_FLAG: '1'}
    manifest = dict(previous, command=command, environment=environment, status='running',
                    binary_sha256=digest(binary), original_run=str(original),
                    dose_formula=dict(primary='P0', total='P0 + S0 + Lp'))
    manifest.pop('verification', None)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'run_manifest.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if (saved['status'] == 'complete' and
            all(saved[key] == manifest[key] for key in ('binary_sha256', 'original_run', 'environment', 'command')) and
            (folder/PLANE_FILE).is_file()):
            return
    write(path, manifest)
    env = {key: value for key, value in os.environ.items() if not key.startswith('BFPN_')}
    with (folder/'run.log').open('w') as log:
        result = subprocess.run(command, env={**env, **environment}, stdout=log, stderr=subprocess.STDOUT)
    manifest['returncode'] = result.returncode
    manifest['status'] = 'complete' if result.returncode == 0 and (folder/PLANE_FILE).is_file() else 'failed'
    write(path, manifest)
    result.check_returncode()
    if manifest['status'] != 'complete':
        raise ValueError(f'Missing corrected plane scores: {folder}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--mirror', action='store_true', help='Run only C and infer the mirrored Cprime score')
    args = parser.parse_args()
    original, out = args.original.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    state = out/'queue_status.json'
    completed = []
    try:
        if args.mirror:
            write(out/'mirror_validation.json', verify_mirror(original))
        write(state, dict(state='building', completed=completed, mirror=args.mirror))
        binary = build(original, out)
        for material in MATERIALS:
            for incidence in CASES:
                for side in SIDES[:1] if args.mirror else SIDES:
                    relative = Path(material)/'gpu'/incidence/side/incidence
                    name = f'{material}/{incidence}/{side}'
                    print(f'GPU start {name}', flush=True)
                    write(state, dict(state='gpu', current=name, completed=completed, mirror=args.mirror))
                    replay(original/relative, out/relative, binary)
                    completed.append(name)
                    print(f'GPU finish {name}', flush=True)
        write(state, dict(state='complete', completed=completed, mirror=args.mirror))
    except Exception as exc:
        write(state, dict(state='failed', error=repr(exc), completed=completed, mirror=args.mirror))
        raise


if __name__ == '__main__':
    main()
