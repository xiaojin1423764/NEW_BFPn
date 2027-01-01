#!/usr/bin/env python3
"""Verify the frozen cuboid sigma101 baseline or replay one archived configuration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / 'cuboid_baseline.lock.json'
CASES = ('water100', 'water230', 'bone100', 'bone230')
ANGLES = (11, 21)


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def resolve(path, external):
    return external / path.removeprefix('BFPn_GPU/') if path.startswith('BFPn_GPU/') else ROOT / path


def verify_files(hashes, external):
    for key, expected in hashes.items():
        path = resolve(key, external)
        if sha256(path) != expected:
            raise ValueError(f'Baseline checksum mismatch: {path}')


def verify(lock, cases, angles, external, archive=False):
    for case in cases:
        config = lock['cases'][case]
        verify_files(lock['solvers'][config['solver']], external)
        verify_files(config['reference_sha256'], external)
        for n in angles:
            run = config['runs'][str(n)]
            command = run['command']
            if '--eq15-straggling' not in command or '--straggling-table' in command:
                raise ValueError(f'{case} {n}x{n}: active run is not paper T(E)')
            if 'BFPN_PRIMARY_ELASTIC_JUMP' in run['environment']:
                raise ValueError(f'{case} {n}x{n}: active run enables elastic jump')
            verify_files(run['inputs_sha256'], external)
            if archive:
                verify_files(run['legacy_artifact_sha256'], external)
            print(f'{case} {n}x{n}: active paper-T/no-jump profile verified' +
                  ('; legacy archive verified' if archive else '; output rerun pending'), flush=True)


def replay(run, external, out):
    def expand(arg):
        if arg == '@output':
            return str(out)
        if arg.startswith('@path:'):
            return str(resolve(arg.removeprefix('@path:'), external))
        return arg

    cmd = [expand(arg) for arg in run['command']]
    env = {key: value for key, value in os.environ.items() if not key.startswith('BFPN_')}
    env.update({key: expand(path) for key, path in run['environment'].items()})
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'command': cmd, 'environment': {key: env[key] for key in run['environment']},
                'baseline_lock_sha256': sha256(LOCK), 'inputs_sha256': run['inputs_sha256']}
    (out / 'baseline_replay.json').write_text(json.dumps(manifest, indent=2) + '\n')
    with (out / 'run.log').open('x') as log:
        subprocess.run(['stdbuf', '-oL', *cmd], cwd=out, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'Replay finished: {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=CASES)
    p.add_argument('--angle', type=int, choices=ANGLES)
    p.add_argument('--external', type=Path, default=ROOT.parents[2] / 'BFPn_GPU')
    p.add_argument('--run-to', type=Path, help='replay one case and angle in a new output directory')
    p.add_argument('--archive', action='store_true', help='also verify checksums for the superseded historical outputs')
    args = p.parse_args()
    if args.run_to and not (args.case and args.angle):
        p.error('--run-to requires --case and --angle')
    lock = read_json(LOCK)
    external = args.external.resolve()
    try:
        verify(lock, (args.case,) if args.case else CASES, (args.angle,) if args.angle else ANGLES, external, args.archive)
        if args.run_to:
            replay(lock['cases'][args.case]['runs'][str(args.angle)], external, args.run_to.resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        p.exit(1, f'{err}\n')


if __name__ == '__main__':
    main()
