#!/usr/bin/env python3
"""Replay Water230 with the old removal table and only the Water330 birth kernel swapped."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from run_water230_full_fine_t import ROOT, digest, write
from run_water230_wide_birth_control import OUT as CONTROL, kernel_arrays, read

OUT = ROOT / 'results/water230-water330-birth-only-20261228'
SWEEP = ROOT / 'results/water330-energy-sweep-20261228'
BASE = CONTROL / 'gpu/run_manifest.json'
BIRTH = OUT / 'input/joint_source_angle11.bin'
ORIGINAL_BIRTH = SWEEP / 'input/joint_source_angle11.bin'
SWEEP_RUN = SWEEP / 'gpu/water230/run_manifest.json'
SWEEP_CURVE = SWEEP / 'analysis/corrected_sigmaE1/water230_idd.csv'
CONTROL_CURVE = CONTROL / 'analysis/water230_wide_birth_idd.csv'
REFERENCE = CONTROL / 'fluka_wide/curves.csv'


def prepare(base):
    sweep = json.loads(SWEEP_RUN.read_text())
    calibration = json.loads((SWEEP / 'water330_sigma101_manifest.json').read_text())
    old_birth = Path(base['environment']['BFPN_JOINT_BIRTH_SOURCE'])
    assert sweep['matched_101_birth_sha256'] == calibration['matched_101_birth_source_sha256'] == digest(ORIGINAL_BIRTH)
    assert digest(old_birth) == base['joint_source_sha256']
    assert calibration['matched_101_birth_source_angle11']['chart_width'] == 2
    assert calibration['energy_grid']['minimum_MeV'] == 1.0 and calibration['energy_grid']['width_MeV'] == .518
    header, k, a, rate = kernel_arrays(ORIGINAL_BIRTH)
    old_header, _, old_a, _ = kernel_arrays(old_birth)
    _, ng, nu, nv, bands, fields = map(int, header)
    bins = int(old_header[1])
    np.testing.assert_array_equal(header[[0, 2, 3, 4, 5]], old_header[[0, 2, 3, 4, 5]])
    np.testing.assert_array_equal(a, old_a)
    assert bins == 500 and ng == 700 and nu == nv == 11
    k = k.reshape(bands, ng, ng)
    assert not k[:, bins:, :bins].any(), 'The restricted grid would discard births from retained parent bins'
    BIRTH.parent.mkdir(parents=True, exist_ok=True)
    with BIRTH.open('wb') as f:
        old_header.tofile(f)
        np.ascontiguousarray(k[:, :bins, :bins]).tofile(f)
        a.tofile(f)
        rate.reshape(ng, nu * nv, fields, 2)[:bins].tofile(f)
    write(BIRTH.parent / 'birth_manifest.json', {
        'upstream_path': str(ORIGINAL_BIRTH), 'upstream_sha256': digest(ORIGINAL_BIRTH),
        'restricted_sha256': digest(BIRTH), 'original_groups': ng, 'retained_groups': bins,
        'energy_min_MeV': 1.0, 'group_width_MeV': .518, 'removed_births_from_retained_parent_groups': 0,
        'angular_matrices_bitwise_equal_to_old_230_wide_birth': True,
        'birth_acceptance_half_width': 2, 'transport_half_width': 1,
        'method': 'Exact restriction of the existing Water330 birth table to the first 500 aligned groups; no refit or rescaling.',
    })


def gpu():
    base = json.loads(BASE.read_text())
    out = OUT / 'gpu'
    out.mkdir(parents=True, exist_ok=True)
    log = out / 'run.log'
    if log.exists():
        raise FileExistsError(log)
    prepare(base)
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    cfg = dict(base['environment'])
    assert not any('JUMP' in k for k in cfg)
    assert digest(Path(cfg['BFPN_WATER230_PRIMARY_SIGMA101'])) == base['sigma101_sha256']
    cfg['BFPN_JOINT_BIRTH_SOURCE'] = str(BIRTH)
    env.update(cfg)
    cmd = base['command'].copy()
    assert digest(Path(cmd[0])) == base['solver_sha256']
    assert '--eq15-straggling' in cmd
    cmd[cmd.index('--output-dir') + 1] = str(out)
    write(out / 'run_manifest.json', {**base, 'base_manifest': str(BASE), 'command': cmd, 'environment': cfg,
                                    'joint_source_sha256': digest(BIRTH), 'changed_physical_input': 'joint birth source only'})
    with log.open('x') as stream:
        subprocess.run(['stdbuf', '-oL', *cmd], env=env, cwd=out, stdout=stream, stderr=subprocess.STDOUT, check=True)
    text = log.read_text()
    assert 'Solver completed.' in text and 'Step 2000, t = 40/40' in text


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    control, sweep, ref = map(read, (CONTROL_CURVE, SWEEP_CURVE, REFERENCE))
    out = OUT / 'gpu'
    g, s, coeff = map(read, (out / 'dose_components_audit.csv', out / 'secondary_score_partition.csv',
                              out / 'sigma101_coefficients.csv'))
    base = json.loads(BASE.read_text())
    np.testing.assert_array_equal(coeff['primary_loss'], np.loadtxt(base['environment']['BFPN_WATER230_PRIMARY_SIGMA101']))
    x = control['depth_cm']
    for z in (sweep['depth_cm'], ref['depth_cm'], g['depth_cm'] - .01, s['depth_cm'] - .01):
        np.testing.assert_allclose(x, z, rtol=0, atol=2e-11)
    np.testing.assert_array_equal(ref['FLUKA_total'], control['FLUKA_total_wide'])
    p, sec = g['primary_continuous'], s['secondary_continuous']
    np.testing.assert_array_equal(p, control['GPU_primary'])
    norm = lambda y: 100 * np.maximum(y, 0) / np.max(y)

    def stats(y, f):
        def err(d):
            return {'mae': float(np.mean(abs(d))), 'rmse': float(np.sqrt(np.mean(d*d)))}
        return {'normalized_pp': err(norm(y) - norm(f)), 'raw_MeV_per_cm_per_incident': err(y-f),
                'peak_bias_percent': float(100*(np.max(y)/np.max(f)-1)),
                'peak_depth_cm': float(x[np.argmax(y)]), 'FLUKA_peak_depth_cm': float(x[np.argmax(f)])}

    rows = {
        'Primary': (ref['FLUKA_primary'], control['GPU_primary'], p, sweep['GPU_primary']),
        'Secondary': (ref['FLUKA_secondary'], control['GPU_secondary_wide'], sec, sweep['GPU_total'] - sweep['GPU_primary']),
        'Total': (ref['FLUKA_total'], control['GPU_total_wide'], p+sec, sweep['GPU_total']),
    }
    names = ('old_230_both', 'old_230_sigma101_and_330_birth', 'original_330_both_700_groups')
    results = {'FLUKA_reference': str(REFERENCE), 'depth_window_cm': [0, 40],
               'primary_max_abs_change_MeV_per_cm_per_incident': float(np.max(abs(p-control['GPU_primary']))),
               'secondary_integral_MeV_per_incident': {k: float(np.sum(v)*.02) for k, v in zip(('FLUKA', *names), rows['Secondary'])},
               'scores': {score: {k: stats(v, vals[0]) for k, v in zip(names, vals[1:])} for score, vals in rows.items()}}
    analysis = OUT / 'analysis'
    analysis.mkdir(exist_ok=True)
    write(analysis / 'water230_water330_birth_only_metrics.json', results)
    np.savetxt(analysis / 'water230_water330_birth_only_idd.csv', np.column_stack([x, *[v for vals in rows.values() for v in vals]]),
               delimiter=',', comments='', header=','.join(['depth_cm']+[f'{s}_{name}' for s in rows for name in ('FLUKA',*names)]))
    fig, axes = plt.subplots(3, 2, figsize=(11.69, 10), layout='constrained')
    fig.suptitle('Water230 | old removal table, swap only the 101 birth source | paper T(E), no jump')
    labels = ('FLUKA, ±2 birth', 'Old 230 removal and birth; 500 groups', 'Old 230 removal + 330 birth; 500 groups',
              'Original 330 removal and birth; 700 groups')
    for (score, vals), (left, right) in zip(rows.items(), axes):
        for ax, convert, unit in ((left, lambda y:y, 'MeV/cm per incident proton'), (right, norm, '% of own peak')):
            for y, style, label in zip(vals, ('k-', 'C1:', 'C0-', 'C2--'), labels):
                ax.plot(x, convert(y), style, label=label)
            ax.set(xlim=(0, 40), xlabel='Depth (cm)', ylabel=unit, title=score)
            ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(analysis / 'water230_water330_birth_only_idd.pdf')
    plt.close(fig)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if not args.report_only:
        gpu()
    report()
