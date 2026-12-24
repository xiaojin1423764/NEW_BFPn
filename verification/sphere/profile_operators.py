#!/usr/bin/env python3
"""Profile a short, otherwise unchanged full sphere solve on the requested grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from run_sphere import DEFAULT_BINARY, HERE, ROOT, SphereGeometry, command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, default=DEFAULT_BINARY)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=6)
    p.add_argument('--nx', type=int, default=4000)
    p.add_argument('--ny', type=int, default=24)
    p.add_argument('--ly', type=float, default=8)
    p.add_argument('--lz', type=float, default=8)
    p.add_argument('--ng', type=int, default=1000)
    p.add_argument('--angles', type=int, default=13)
    p.add_argument('--energy', type=float, default=100)
    p.add_argument('--sigma-yz', type=float, default=0.3)
    p.add_argument('--point-source', action='store_true')
    p.add_argument('--source-mode', choices=('default', 'flat', 'tiled', 'reference'), default='default')
    p.add_argument('--profiler', choices=('none', 'nsys', 'ncu'), default='none')
    p.add_argument('--tool', type=Path)
    p.add_argument('--kernel', default='separatedSourceAngularKernel')
    p.add_argument('--launch-skip', type=int, default=0)
    p.add_argument('--privileged-profiler', action='store_true', help='Run ncu via passwordless sudo when GPU counters require it')
    args = p.parse_args()
    if args.steps <= 0 or args.steps > args.nx:
        p.error('steps must lie between 1 and nx')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    geometry = SphereGeometry(20, 10, 0)
    config = SimpleNamespace(binary=args.binary, nx=args.nx, ny=args.ny, nz=args.ny,
                             ly=args.ly, lz=args.lz,
                             sigma_yz=args.sigma_yz, point_source=args.point_source,
                             ng=args.ng, angles=args.angles, energy=args.energy,
                             material='water', primary_only=False)
    cmd = command(config, geometry, out)
    cmd[cmd.index('--time')+1] = str(geometry.march_length*args.steps/args.nx)
    env = dict(os.environ, BFPN_SPHERE_RADIUS='20', BFPN_SPHERE_SOURCE_DEG='10',
               BFPN_SPHERE_TILT_DEG='0', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    for key in ('BFPN_SOURCE_REFERENCE', 'BFPN_SOURCE_TILED', 'BFPN_SOURCE_FLAT', 'BFPN_SOURCE_SHARED'):
        env.pop(key, None)
    if args.source_mode != 'default':
        env['BFPN_SOURCE_'+args.source_mode.upper()] = '1'
    libs = sorted((ROOT/'verification/figure9/venv/lib').glob('python*/site-packages/nvidia/*/lib'))
    env['LD_LIBRARY_PATH'] = ':'.join([*(str(d) for d in libs), env.get('LD_LIBRARY_PATH', '')])
    launch = cmd
    if args.profiler == 'nsys':
        launch = [str(args.tool), 'profile', '--trace=cuda,nvtx', '--sample=none',
                  '--cpuctxsw=none', '--force-overwrite=true', '-o', str(out/'trace'), *cmd]
    elif args.profiler == 'ncu':
        launch = [str(args.tool), '--section', 'SpeedOfLight', '--section', 'MemoryWorkloadAnalysis',
                  '--section', 'SchedulerStats', '--section', 'LaunchStats', '--section', 'Occupancy',
                  '--kernel-name', 'regex:'+args.kernel,
                  '--launch-skip', str(args.launch_skip), '--launch-count', '1',
                  '--force-overwrite', '-o', str(out/'kernel'), *cmd]
        if args.privileged_profiler:
            keys = ('LD_LIBRARY_PATH', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    *(key for key in env if key.startswith('BFPN_')))
            launch = ['sudo', '-n', 'env', *(f'{key}={env[key]}' for key in keys), *launch]
    manifest = dict(command=cmd, launch=launch, status='running', steps=args.steps,
                    binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                    environment={k: value for k, value in env.items() if k.startswith('BFPN_')},
                    note='Short depth interval; Lx, ds, physical operators and all other grids unchanged.')
    path = out/'profile_manifest.json'
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    start = time.monotonic()
    with (out/'run.log').open('w') as log:
        result = subprocess.run(launch, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    artifact = out/('trace.nsys-rep' if args.profiler == 'nsys' else 'kernel.ncu-rep')
    profile_ok = args.profiler == 'none' or artifact.exists()
    manifest.update(returncode=result.returncode, wall_seconds=time.monotonic()-start,
                    status='complete' if result.returncode == 0 and profile_ok else 'failed')
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2), flush=True)
    result.check_returncode()
    if not profile_ok:
        raise RuntimeError('Profiler did not produce a report; inspect '+str(out/'run.log'))


if __name__ == '__main__':
    main()
