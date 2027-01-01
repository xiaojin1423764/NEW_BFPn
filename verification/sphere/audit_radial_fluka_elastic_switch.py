#!/usr/bin/env python3
"""Isolate the effect of FLUKA nuclear elastic scattering on the radial IDD."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re

import numpy as np

import run_water_radial_energy_sweep as sweep

H = sweep.baseline.helper
OUT = sweep.OUT / 'fluka-elastic-switch'
DENSITIES = {'water': 1.0, 'bone': 1.757}
SCORES = ('beam_primary', 'chart')
CASES = ('water230', 'bone230', 'water100', 'water180', 'water150', 'bone100')
THRESHOLD = f'{"THRESHOLD":<10}'+''.join(f'{v:10.1f}' for v in (0, 0, 2, 0, 0, 0))


def counts(text, key):
    found = re.findall(rf'Total number of {key}:\s*(\d+)', text)
    if len(found) != 1:
        raise ValueError(f'Missing or repeated FLUKA summary: {key}')
    return int(found[0])


def run(case, side, seed):
    archive = sweep.OUT if case in ('water150', 'water180') else sweep.ARCHIVE
    source = archive / case / 'fluka/radial' / side / str(seed)
    target = OUT / case / side / str(seed)
    reference = json.loads((source / 'status.json').read_text())
    if reference['state'] != 'complete':
        raise ValueError(f'Incomplete reference: {source}')
    inp = (source / 'lineage.inp').read_text()
    if '\nTHRESHOLD' in inp or inp.count('\nSTART') != 1:
        raise ValueError(f'Unexpected FLUKA input: {source}')
    deck = inp.replace('\nSTART', '\n'+THRESHOLD+'\nSTART')
    binary = source / 'lineage_solver'
    env = dict(os.environ, FLUPRO=str(H.FLUKA), PATH=str(H.FLUKA/'bin')+os.pathsep+os.environ['PATH'])
    cmd = [str(H.FLUKA/'bin/rfluka'), '-e', str(binary), '-M', '1', 'lineage']
    target.mkdir(parents=True, exist_ok=True)
    manifest = dict(reference=reference, source=str(source), binary_sha256=H.digest(binary),
                    baseline_input_sha256=H.digest(source/'lineage.inp'), change=THRESHOLD, command=cmd)
    status = target / 'status.json'
    if status.exists() and json.loads(status.read_text()) == {**manifest, 'state':'complete'}:
        return target
    (target / 'lineage.inp').write_text(deck)
    H.write(status, {**manifest, 'state': 'running'})
    H.logged(cmd, target, 'run.log', env)
    before, after = [(folder/'lineage001.out').read_text() for folder in (source,target)]
    for text in (before,after):
        if counts(text, 'primaries run') != reference['histories'] or 'End of FLUKA' not in text:
            raise ValueError(f'Incomplete FLUKA output: {target}')
    if counts(before, 'elastic interactions') == 0 or counts(after, 'elastic interactions') != 0:
        raise ValueError(f'Incorrect elastic switch: {target}')
    if counts(after, r'inelastic interactions \(stars\)') == 0:
        raise ValueError(f'Unexpected loss of inelastic interactions: {target}')
    density = DENSITIES[reference['material']]
    columns = {'depth_cm': H.X}
    ref = sweep.read(source/'idd.csv')
    np.testing.assert_array_equal(ref['depth_cm'],H.X)
    for unit, key in H.BINS.items():
        if key not in SCORES:
            continue
        def score(path):
            return (density*25*H.binary_dose(path/f'lineage001_fort.{unit}', H.TALLY_NAMES[unit])).reshape(2000,2).mean(1)
        np.testing.assert_allclose(score(source),ref[key],rtol=1e-13,atol=1e-14)
        columns['on_'+key] = ref[key]
        columns['off_'+key] = score(target)
    np.savetxt(target/'idd.csv', np.column_stack(list(columns.values())), delimiter=',',
               header=','.join(columns), comments='')
    H.write(status, {**manifest, 'state': 'complete'})
    print(f'{case} {side} {seed}: nuclear elastic interactions {counts(before,"elastic interactions")} -> 0',flush=True)
    return target


def summarize(case, folders):
    runs = [sweep.read(folder/'idd.csv') for folder in folders]
    f = lambda a,k: np.column_stack([a[k+'beam_primary'],a[k+'beam_primary']+a[k+'chart']])
    on, off = (np.array([f(a,k) for a in runs]) for k in ('on_','off_'))
    metrics = sweep.metrics(H.X,off.mean(axis=0),on.mean(axis=0))
    for j, part in enumerate(('primary','total')):
        m = metrics[part]
        m['off_over_on_run_peak_changes_percent'] = (100*(off[:,:,j].max(1)/on[:,:,j].max(1)-1)).tolist()
        m['off_over_on_plateau_integral_change_percent'] = float(100*(off[:,H.X<18,j].sum()/on[:,H.X<18,j].sum()-1))
    np.savetxt(OUT/case/'idd.csv',np.column_stack([H.X,on.mean(axis=0),off.mean(axis=0)]),delimiter=',',comments='',
               header='AB_depth_cm,elastic_on_primary,elastic_on_total,elastic_off_primary,elastic_off_total')
    H.write(OUT/case/'metrics.json',metrics)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases',nargs='*',default=CASES)
    p.add_argument('--jobs',type=int,default=10)
    args = p.parse_args()
    if not set(args.cases) <= set(CASES):
        p.error(f'cases must be selected from {CASES}')
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {case:[pool.submit(run,case,side,seed) for side in sweep.RADIAL for seed in H.SEEDS] for case in args.cases}
        for case, futures in jobs.items():
            metrics = summarize(case,[job.result() for job in futures])
            print(case, 'primary/total peak change:',*(f'{v["peak_bias_percent"]:+.3f}%' for v in metrics.values()),flush=True)


if __name__ == '__main__':
    main()
