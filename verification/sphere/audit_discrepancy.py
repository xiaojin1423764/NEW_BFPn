#!/usr/bin/env python3
"""Controlled sphere diagnostics; never refit coefficients or overwrite runs.

The primary-only controls stop at s=12 cm, after the 100 MeV peak.  They
retain R=20, Lx=40 and ds=0.02 (0.01 for the depth control).  Their integrals
are therefore partial-domain diagnostics, not full-sphere energy balances.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from run_sphere import HERE, ROOT, command, remap, SphereGeometry


CASES = {
    'primary_coarse': {},
    'primary_ng500': {'ng': 500},
    'primary_ng1000': {'ng': 1000},
    'primary_angle11': {'ng': 500, 'angles': 11},
    'primary_space48': {'ng': 500, 'ny': 48, 'nz': 48},
    'primary_step_half': {'ng': 500, 'nx': 4000},
    'axis_ng128': {'extra': ['--no-angle', '--no-transport']},
    'axis_ng500': {'ng': 500, 'extra': ['--no-angle', '--no-transport']},
    'axis_ng1000': {'ng': 1000, 'extra': ['--no-angle', '--no-transport']},
}


def run_case(output, name):
    folder = output/name
    folder.mkdir(parents=True, exist_ok=False)
    params = dict(binary=HERE/'build-cuda/build/bfp_full_metric_solver',
                  nx=2000, ny=24, nz=24, ly=40, lz=40, ng=128, angles=5,
                  energy=100, material='water', primary_only=True, point_source=True)
    params.update({k: v for k, v in CASES[name].items() if k != 'extra'})
    args = argparse.Namespace(**params)
    geometry = SphereGeometry(20, 10, 0)
    cmd = command(args, geometry, folder)
    cmd[cmd.index('--time')+1] = '12'
    cmd += CASES[name].get('extra', [])
    env = dict(os.environ, BFPN_SPHERE_RADIUS='20', BFPN_SPHERE_SOURCE_DEG='10',
               BFPN_SPHERE_TILT_DEG='0', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    libs = sorted((ROOT/'verification/figure9/venv/lib').glob('python*/site-packages/nvidia/*/lib'))
    env['LD_LIBRARY_PATH'] = ':'.join([*(str(d) for d in libs), env.get('LD_LIBRARY_PATH', '')])
    manifest = dict(command=cmd, geometry=geometry.metadata(), status='running',
                    note='Primary-only diagnostic, truncated at s=12 cm; unchanged material tables.')
    inputs = [Path(cmd[cmd.index('--stopping-table')+1])]
    for flag in ('--data', '--secondary-data'):
        inputs.extend(Path(cmd[cmd.index(flag)+1]).glob('*.txt'))
    manifest['inputs_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    manifest['binary_sha256'] = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    path = folder/'run_manifest.json'
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    with (folder/'run.log').open('w') as log:
        result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    manifest.update(returncode=result.returncode, status='failed' if result.returncode else 'solver_finished')
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    result.check_returncode()
    manifest['verification'] = remap(folder, geometry, 2000, dy=args.ly/args.ny)
    manifest['status'] = 'complete'
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    print(folder, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE/'results/discrepancy-audit')
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    args = p.parse_args()
    for name in args.cases:
        run_case(args.output.resolve(), name)
