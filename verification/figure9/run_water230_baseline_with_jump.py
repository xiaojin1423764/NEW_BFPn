#!/usr/bin/env python3
"""Run the locked 11x11 Water230 cuboid profile with only the historical jump enabled."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from verify_cuboid_baseline import LOCK, ROOT, read_json, resolve, sha256, verify

OUT = ROOT / 'results/water230-locked-baseline-jump-20261228'
CONTROL = ROOT / 'results/water230-paper-T-no-jump-20261227/angle11'
TABLE = ROOT / 'primary_elastic_jump_audit/kernel/elastic_jump_64.txt'
EXTERNAL = ROOT.parents[2] / 'BFPn_GPU'
KEY = 'BFPN_PRIMARY_ELASTIC_JUMP'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def run():
    lock = read_json(LOCK)
    verify(lock, ('water230',), (11,), EXTERNAL)
    cfg = lock['cases']['water230']['runs']['11']
    control_run = CONTROL / 'gpu/run_manifest.json'
    control = read_json(control_run)
    out = OUT / 'gpu'

    def expand(v):
        if v.startswith('@path:'):
            return str(resolve(v.removeprefix('@path:'), EXTERNAL))
        return str(out) if v == '@output' else v

    command = list(map(expand, cfg['command']))
    settings = {k: expand(v) for k, v in cfg['environment'].items()}
    expected = control['command'].copy()
    expected[expected.index('--output-dir') + 1] = str(out)
    assert command == expected and settings == control['environment'] and KEY not in settings
    assert '--eq15-straggling' in command and '--straggling-table' not in command
    validation = read_json(TABLE.with_name('validation_64.json'))
    assert validation['complete'] and sha256(TABLE) == validation['table_sha256']
    inputs = {k: sha256(Path(v)) for k, v in settings.items()}
    for option in ('--stopping-table',):
        inputs[option] = sha256(Path(command[command.index(option) + 1]))
    assert 'Step 2000, t = 40/40' in (CONTROL / 'gpu/run.log').read_text()
    out.mkdir(parents=True, exist_ok=False)
    settings[KEY] = str(TABLE)
    write_json(out / 'run_manifest.json', {'command': command, 'environment': settings, 'input_sha256': inputs,
               'numeric_change': KEY, 'baseline_lock_sha256': sha256(LOCK), 'control_manifest': str(control_run),
               'control_manifest_sha256': sha256(control_run), 'solver_sha256': sha256(Path(command[0])),
               'elastic_jump_sha256': sha256(TABLE), 'T': cfg['T_model']})
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(settings)
    log = out / 'run.log'
    print(f'Running Water230 paper-T 11x11, with only jump enabled: {out}', flush=True)
    with log.open('x') as f:
        subprocess.run(['stdbuf', '-oL', *command], cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    text = log.read_text()
    assert 'Step 2000, t = 40/40' in text and 'Solver completed.' in text


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def read(path):
        return np.genfromtxt(path, delimiter=',', names=True)

    refpath = CONTROL / 'analysis/water230_11x11_paper_T_no_jump_idd.csv'
    ref = read(refpath)
    g, s, old, old_s, old_c, new_c = (read(p) for p in (
        OUT / 'gpu/dose_components_audit.csv', OUT / 'gpu/secondary_score_partition.csv',
        CONTROL / 'gpu/dose_components_audit.csv', CONTROL / 'gpu/secondary_score_partition.csv',
        CONTROL / 'gpu/sigma101_coefficients.csv', OUT / 'gpu/sigma101_coefficients.csv'))
    ledger = read(OUT / 'gpu/primary_elastic_energy_ledger.csv')
    np.testing.assert_array_equal(old_c, new_c)
    assert len(ledger) == 8000 and all(len(a) == 2000 for a in (g, s, old, old_s))
    np.testing.assert_allclose(ledger['dx_cm'], .005, rtol=0, atol=1e-15)
    assert np.isfinite(ledger['current_after']).all()
    for audit in ('stopping_faces_audit.csv', 'straggling_audit.csv', 'secondary_kernel_audit.csv'):
        assert sha256(OUT / 'gpu' / audit) == sha256(CONTROL / 'gpu' / audit), audit
    x = ref['depth_cm']
    for a in (g, s, old, old_s):
        np.testing.assert_allclose(a['depth_cm'] - .01, x, rtol=0, atol=2e-11)
    series = {'Primary': (ref['FLUKA_primary'], old['primary_continuous'], g['primary_continuous']),
              'Total': (ref['FLUKA_matched_total'], old['primary_continuous'] + old_s['secondary_continuous'],
                        g['primary_continuous'] + s['secondary_continuous'])}
    metrics = {'reference_csv': str(refpath), 'depth_cm': [0, 40], 'scores': {}, 'jump_ledger': {
        'substeps': len(ledger),
        'primary_energy_current_removed_MeV_per_incident': float(np.sum(ledger['current_before'] - ledger['current_after'])),
        'primary_number_current_removed': float(np.sum(ledger['number_before'] - ledger['number_after'])),
    }}

    def norm(y):
        return 100 * np.maximum(y, 0) / y.max()

    def errors(d):
        return {'mae': float(np.mean(abs(d))), 'rmse': float(np.sqrt(np.mean(d*d)))}

    names = ('FLUKA', 'GPU no jump', 'GPU with jump')
    fig, ax = plt.subplots(2, 2, figsize=(11.69, 8.27), layout='constrained')
    fig.suptitle('Water230 cuboid | 11×11, 500 energy groups, paper T(E) | only primary elastic jump changed')
    for row, (kind, (r, *curves)) in enumerate(series.items()):
        metrics['scores'][kind] = {name: {
            'normalized_pp': errors(norm(v) - norm(r)), 'raw_MeV_per_cm_per_incident': errors(v-r),
            'peak_bias_percent': float(100*(v.max()/r.max()-1)), 'peak_depth_cm': float(x[v.argmax()]),
            'peak_MeV_per_cm_per_incident': float(v.max()), 'FLUKA_peak_MeV_per_cm_per_incident': float(r.max()),
            'FLUKA_peak_depth_cm': float(x[r.argmax()]),
        } for name, v in zip(names[1:], curves)}
        for a, convert, unit in ((ax[row,0], lambda y: y, 'MeV/cm per incident proton'),
                                 (ax[row,1], norm, '% of own peak')):
            for y, style, name in zip((r, *curves), ('k-', 'C1--', 'C0-'), names):
                a.plot(x, convert(y), style, label=name)
            a.set(xlabel='Depth (cm)', ylabel=unit, xlim=(0, 40), title=kind)
            a.legend()
            a.grid(alpha=.25)
    path = OUT / 'analysis'
    path.mkdir(exist_ok=True)
    write_json(path / 'water230_jump_on_off_metrics.json', metrics)
    fig.savefig(path / 'water230_jump_on_off_idd.pdf')
    plt.close(fig)
    np.savetxt(path / 'water230_jump_on_off_idd.csv', np.column_stack([x, *series['Primary'], *series['Total']]),
               delimiter=',', comments='', header='depth_cm,FLUKA_primary,GPU_primary_no_jump,GPU_primary_jump,FLUKA_total,GPU_total_no_jump,GPU_total_jump')
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report-only', action='store_true')
    args = p.parse_args()
    if not args.report_only:
        run()
    report()
