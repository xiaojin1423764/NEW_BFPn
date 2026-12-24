#!/usr/bin/env python3
"""Replay the archived C/Cprime radial pair with a birth-direction deposit tally."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from fluka_reference import FLUKA, digest, parse_lis, write
from run_bone230_particle_groups import score

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
REF = RESULTS / 'sigma101-mirror-dual-20261217/bone230/fluka/radial'
OUT = RESULTS / 'bone230-dual-fixed-primary-secondary-audit'
TEMPLATE = HERE / 'bone230_birth_direction_audit.f.in'
SIDES = ('C', 'Cprime')
BASE = {51: 'total', 52: 'beam_primary', 53: 'all_protons'}


def replay(root, side, fluka, delta_off=False, template=TEMPLATE):
    folder = root / ('delta_off' if delta_off else 'matched') / side
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, FLUPRO=str(fluka))
    ref = REF / side
    inp = ref / 'sphere.inp'
    original = json.loads((ref / 'run_manifest.json').read_text())
    if digest(inp) != original['input_sha256'] or original['histories_per_cycle'] != 50000:
        raise ValueError(f'Unexpected reference input: {inp}')
    original_cards = inp.read_text()
    axes = next(line.split(',') for line in original_cards.splitlines() if line.startswith('BEAMAXES,'))
    if float(axes[1]) != 0.984807753012208 or float(axes[3]) != (1 if side == 'C' else -1)*0.1736481776669303:
        raise ValueError(f'Unexpected beam axes: {axes}')
    source = folder / 'tag.f'
    cards = 'USERDUMP,100,49,0,1,0,0,MATCHED\n'
    if delta_off:
        cards = 'DELTARAY,-1,0,0,PBONE,PBONE,1\n'
        exe = fluka / 'bin/fluka'
    else:
        source.write_text(template.read_text().replace('@EY@', axes[3]+'D0'))
        exe = folder / 'tagged_fluka'
        with (folder / 'build.log').open('w') as log:
            for args in (('fff', source.name), ('lfluka', '-o', exe.name, 'tag.o')):
                subprocess.run([str(fluka/'bin'/args[0]), *args[1:]], cwd=folder, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
    (folder / 'sphere.inp').write_text(original_cards.replace('START,', cards+'START,', 1))
    cycles = original['cycles']
    cmd = [str(fluka/'bin/rfluka'), '-e', str(exe), '-M', str(cycles), 'sphere']
    meta = dict(state='running', reference=str(inp), reference_sha256=digest(inp),
                input_sha256=digest(folder/'sphere.inp'), command=cmd, version=(fluka/'Version.tag').read_text(),
                cycles=cycles, histories_per_cycle=50000, delta_off=delta_off)
    if not delta_off:
        meta['user_routine_sha256'] = digest(source)
    write(folder/'status.json', meta)
    print(f'Start {folder}', flush=True)
    try:
        with (folder/'run.log').open('w') as log:
            subprocess.run(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        for i in range(1,cycles+1):
            prefix = f'sphere{i:03d}'
            if 'End of FLUKA' not in (folder/f'{prefix}.out').read_text(errors='replace'):
                raise RuntimeError(f'FLUKA did not finish: {folder}/{prefix}')
            if not delta_off:
                summary = (folder/f'{prefix}_AUDIT_SUMMARY.dat').read_text().splitlines()[0].split()
                if int(summary[0]) != 50000 or not (folder/f'{prefix}_BIRTHS.csv').is_file():
                    raise RuntimeError(f'Incomplete tag output: {folder}/{prefix}')
        for unit, name in BASE.items():
            data = score(folder, fluka, env, unit, name, cycles)
            if not delta_off:
                np.testing.assert_array_equal(data, parse_lis(ref/f'{name}.lis', 20),
                                             err_msg=f'Unmodified USRBIN differs: {side}/{name}')
        write(folder/'status.json', dict(meta, state='complete', default_scores_identical=not delta_off))
        print(f'Complete {folder}', flush=True)
    except Exception as exc:
        write(folder/'status.json', dict(meta, state='failed', error=repr(exc)))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--fluka', type=Path, default=FLUKA)
    p.add_argument('--tag-template', type=Path, default=TEMPLATE)
    p.add_argument('--skip-delta-off', action='store_true')
    args = p.parse_args()
    root = args.output.resolve()
    with ThreadPoolExecutor(max_workers=3) as pool:
        # The C delta-off reference already exists on this exact beam and seed.
        jobs = [pool.submit(replay, root, side, args.fluka.resolve(), template=args.tag_template) for side in SIDES]
        if not args.skip_delta_off:
            jobs.append(pool.submit(replay, root, 'Cprime', args.fluka.resolve(), True))
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
