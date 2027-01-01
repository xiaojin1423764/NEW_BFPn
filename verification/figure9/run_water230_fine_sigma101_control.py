#!/usr/bin/env python3
"""Sample Water sigma101 at 0.125 MeV and change only its table in a 500-group run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

import run_water_energy_sweep as sweep
from run_water230_full_fine_t import digest
from run_water230_source_lineage import FLUKA, TEMPLATE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/water230-fine-sigma101-control-20261228'
OLD = ROOT / 'results/water230-full-sigma101-20261227/angle11'
BEAM_MEV = 255
HISTORIES = 500_000
SEEDS = (4125501, 4125502, 4125503, 4125504)
N_FINE, E_FINE_MAX = 2000, 250.0
N_SCORE, E_SCORE_MAX = 2080, 260.0  # Extra bins audit the beam energies beyond 250 MeV.
SOURCE_DECK = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230/paper_water_230.inp'
TABLE = OUT / 'input/water_sigma101_fine_to_gpu500_cm_inverse.txt'
REFERENCE_CSV = OLD / 'analysis/water230_11x11_full_sigma101_paper_T_matched_integral_idd.csv'
MIN_COUNTS = 200


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def score_deck(seed):
    text = SOURCE_DECK.read_text()
    beam, = (line for line in text.splitlines() if line.startswith('BEAM '))
    new_beam = beam[:10] + f'{-BEAM_MEV / 1000:10.4f}{-sweep.momentum_fwhm_for_one_mev(BEAM_MEV):10.7f}' + beam[30:]
    text = replace_once(text, beam, new_beam)
    text = replace_once(text, 'TITLE\nPaper homogeneous water 230 MeV proton beam',
                        f'TITLE\nWater primary sigma101 sampler, {BEAM_MEV} MeV calibration beam')
    text, n = re.subn(r'(?m)^(RANDOMIZ +1\.0 +)\d+$', rf'\g<1>{seed}', text)
    assert n == 1
    text, n = re.subn(r'(?m)^START .+$', 'USERDUMP       100.0      49.0       0.0       1.0                    ELCONT\n'
                      f'START     {HISTORIES:10.1f}', text)
    assert n == 1
    return text


def run_sample(seed):
    out = OUT / 'fluka' / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    source = replace_once(TEMPLATE.read_text(), 'NBIN=500, NHIST=200000', f'NBIN={N_SCORE}, NHIST={HISTORIES}')
    source = replace_once(source, 'EMIN=1.0D0, EMAX=260.0D0', f'EMIN=0.0D0, EMAX={E_SCORE_MAX:.1f}D0')
    # Guard the sample before running so a cache cannot silently use another configuration.
    card = score_deck(seed)
    state_file = out / 'status.json'
    for name, value in [('sample.inp', card), ('removal.f', source)]:
        path = out / name
        if path.exists() and path.read_text() != value:
            raise RuntimeError(f'Cached configuration differs: {path}')
        path.write_text(value)
    table_path = out / 'sample001_PRIMARY_REMOVAL.csv'
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if table_path.exists() and state.get('table_sha256') == digest(table_path):
            return table_path
    env = dict(os.environ, FLUPRO=str(FLUKA), PATH=f'{FLUKA}/bin' + os.pathsep + os.environ['PATH'])
    print(f'START FLUKA {seed}: {HISTORIES} histories', flush=True)
    for stage, cmd in [('compile', ['fff', 'removal.f']), ('link', ['lfluka', '-o', 'sampler', 'removal.o']),
                       ('run', ['rfluka', '-e', str(out / 'sampler'), '-M', '1', 'sample'])]:
        with (out / f'{stage}.log').open('w') as log:
            subprocess.run([str(FLUKA / 'bin' / cmd[0]), *cmd[1:]], cwd=out, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    match = re.search(r'Total number of primaries run:\s*(\d+)', (out / 'sample001.out').read_text())
    assert match and int(match[1]) == HISTORIES
    write_json(state_file, {'seed': seed, 'histories': HISTORIES, 'beam_MeV': BEAM_MEV,
                            'table_sha256': digest(table_path)})
    print(f'DONE FLUKA {seed}', flush=True)
    return table_path


def sample():
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        list(pool.map(run_sample, SEEDS))


def prepare_table():
    """Project counts and lengths individually, then take their ratio."""
    by_seed = []
    raw_dir = OUT / 'input'
    raw_dir.mkdir(parents=True, exist_ok=True)
    dz = E_FINE_MAX / N_FINE
    ef = np.arange(N_FINE + 1) * dz
    for seed in SEEDS:
        d = OUT / 'fluka' / str(seed)
        path = d / 'sample001_PRIMARY_REMOVAL.csv'
        assert json.loads((d / 'status.json').read_text())['table_sha256'] == digest(path)
        a = np.genfromtxt(path, delimiter=',', names=True)
        np.testing.assert_allclose(a['energy_mid_mev'], (np.arange(N_SCORE) + .5) * dz, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(a['inelastic_101_weighted'], a['inelastic_101_count'])
        by_seed.append(a[:N_FINE])
    track = np.sum([a['track_length_cm'] for a in by_seed], axis=0)
    count = np.sum([a['inelastic_101_count'] for a in by_seed], axis=0)
    rate = np.divide(count, track, out=np.full_like(track, np.nan), where=track > 0)
    se = np.divide(np.sqrt(count), track, out=np.full_like(track, np.nan), where=(track > 0) & (count > 0))
    np.savetxt(raw_dir / 'water_sigma101_fine2000.csv',
               np.column_stack((ef[:-1], ef[1:], (ef[:-1] + ef[1:]) / 2, count, track, rate, se)),
               delimiter=',', comments='',
               header='E_lo_MeV,E_hi_MeV,E_mid_MeV,N101,L_cm,sigma101_cm_inverse,counting_SE_cm_inverse')

    archived = json.loads((OLD / 'gpu/run_manifest.json').read_text())
    old_table = Path(archived['environment']['BFPN_WATER230_PRIMARY_SIGMA101'])
    assert digest(old_table) == archived['sigma101_sha256']
    old = np.loadtxt(old_table)
    assert old.shape == (500,)
    eg = 1.0 + np.arange(len(old) + 1) * .518
    gcenter = (eg[:-1] + eg[1:]) / 2
    fraction = np.maximum(0., np.minimum(eg[1:, None], ef[1:]) - np.maximum(eg[:-1, None], ef[:-1])) / dz
    cover = fraction.sum(axis=1) * dz
    count_gpu = fraction @ count
    path_gpu = fraction @ track
    measured = np.divide(count_gpu, path_gpu, out=np.full_like(old, np.nan), where=path_gpu > 0)
    sigma_se = np.divide(np.sqrt((fraction**2) @ count), path_gpu, out=np.full_like(old, np.nan),
                         where=(path_gpu > 0) & (count_gpu > 0))
    use = ((eg[1:] <= E_FINE_MAX) & (count_gpu >= MIN_COUNTS) & (path_gpu > 0))
    np.testing.assert_allclose(cover[use], .518, rtol=0, atol=1e-12)
    assert use[np.argmin(abs(gcenter - 230))] and np.isfinite(measured[use]).all()
    result = np.where(use, measured, old)
    np.savetxt(TABLE, result, fmt='%.17g')
    np.savetxt(raw_dir / 'water_sigma101_gpu500_comparison.csv',
               np.column_stack((eg[:-1], eg[1:], gcenter, count_gpu, path_gpu, old, measured, sigma_se, use, result)),
               delimiter=',', comments='', header='E_lo_MeV,E_hi_MeV,E_mid_MeV,N101_rebinned,L_cm,'
               'sigma101_old_cm_inverse,sigma101_measured_cm_inverse,counting_SE_cm_inverse,new_value_used,sigma101_used_cm_inverse')
    beam_group = int(np.argmin(abs(gcenter - 230)))
    write_json(raw_dir / 'table_manifest.json', {
        'calibration_energy_MeV': BEAM_MEV, 'histories_per_seed': HISTORIES, 'seeds': SEEDS,
        'physical_sample_MeV': [0, E_FINE_MAX], 'fine_groups': N_FINE, 'fine_group_width_MeV': dz,
        'scorer_overflow_MeV': [E_FINE_MAX, E_SCORE_MAX], 'solver_groups': len(old), 'solver_group_width_MeV': .518,
        'path_method': 'Distribute actual primary track segments by energy overlap; weight by track weight.',
        'projection': 'Counts and paths projected by fine-bin overlap fractions, then divided; assumes uniform distributions inside each fine bin.',
        'fallback': 'Use archived values for incomplete coverage or <200 rebinned ICODE 101 events.',
        'replaced_groups': int(use.sum()), 'replaced_energy_centres_MeV': [float(gcenter[use].min()), float(gcenter[use].max())],
        'fine_nonzero_path_bins': int(np.count_nonzero(track)), 'fine_bins_with_at_least_200_events': int(np.sum(count >= 200)),
        'incident_group': {'index': beam_group, 'centre_MeV': float(gcenter[beam_group]),
                           'old_sigma_cm_inverse': float(old[beam_group]), 'new_sigma_cm_inverse': float(result[beam_group]),
                           'counting_SE_cm_inverse': float(sigma_se[beam_group])},
        'old_table': str(old_table), 'old_table_sha256': digest(old_table), 'new_table_sha256': digest(TABLE),
    })
    print(f'TABLE ready: {use.sum()} replaced groups, group {beam_group} old={old[beam_group]:.8g} new={result[beam_group]:.8g}', flush=True)


def gpu():
    archive = OLD / 'gpu/run_manifest.json'
    old = json.loads(archive.read_text())
    cmd = old['command'].copy()
    out = OUT / 'gpu'
    out.mkdir(parents=True, exist_ok=True)
    cmd[cmd.index('--output-dir') + 1] = str(out)
    assert cmd[1] == '2000' and [cmd[cmd.index(x) + 1] for x in ('--ng', '--nmu', '--nom')] == ['500', '11', '11']
    assert '--eq15-straggling' in cmd and '--straggling-table' not in cmd
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(old['environment'])
    assert digest(Path(env['BFPN_JOINT_BIRTH_SOURCE'])) == old['joint_source_sha256']
    assert 'BFPN_PRIMARY_ELASTIC_JUMP' not in env
    env['BFPN_WATER230_PRIMARY_SIGMA101'] = str(TABLE)
    write_json(out / 'run_manifest.json', {
        'comparison_manifest': str(archive), 'comparison_manifest_sha256': digest(archive),
        'command': cmd, 'environment': {k: v for k, v in env.items() if k.startswith('BFPN_')},
        'solver_sha256': digest(Path(cmd[0])), 'new_sigma101_sha256': digest(TABLE),
        'unchanged_joint_source_sha256': old['joint_source_sha256'], 'T': old['T'], 'primary_elastic_jump': False,
    })
    logpath = out / 'run.log'
    print(f'START GPU: 2000 depth steps, 500 energy groups, 11x11 angles, only sigma101 changed. Log: {logpath}', flush=True)
    with logpath.open('w') as log:
        proc = subprocess.Popen(['stdbuf', '-oL', *cmd], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        while True:
            try:
                rc = proc.wait(timeout=60)
                if rc:
                    raise subprocess.CalledProcessError(rc, cmd)
                break
            except subprocess.TimeoutExpired:
                lines = logpath.read_text(errors='replace').splitlines()
                print(next((v for v in reversed(lines) if v.startswith('Step ')), 'GPU initializing'), flush=True)
    log = logpath.read_text(errors='replace')
    assert 'Solver completed.' in log and 'Step 2000, t = 40/40' in log
    print('DONE GPU: 40/40 cm.', flush=True)


def report():
    import matplotlib.pyplot as plt

    def read(path):
        return np.genfromtxt(path, delimiter=',', names=True)

    def errors(y, ref):
        d = y - ref
        return dict(mae=float(np.mean(abs(d))), rmse=float(np.sqrt(np.mean(d**2))))

    def peak_norm(y):
        return 100 * np.maximum(y, 0) / y.max()

    old = read(REFERENCE_CSV)
    g = read(OUT / 'gpu/dose_components_audit.csv')
    s = read(OUT / 'gpu/secondary_score_partition.csv')
    audit = read(OUT / 'gpu/sigma101_coefficients.csv')
    np.testing.assert_array_equal(audit['primary_loss'], np.loadtxt(TABLE))
    x = old['depth_cm']
    for d in (g, s):
        np.testing.assert_allclose(d['depth_cm'] - .01, x, rtol=0, atol=2e-11)
    pairs = (
        ('Primary', old['GPU_primary_continuous'], g['primary_continuous'], old['FLUKA_primary']),
        ('Matched Total', old['GPU_primary_plus_secondary_continuous'],
         g['primary_continuous'] + s['secondary_continuous'], old['FLUKA_primary_plus_matched_secondary']),
    )
    out = OUT / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    result = {'FLUKA_reference_comparison': str(REFERENCE_CSV), 'comparison_curve_sha256': digest(REFERENCE_CSV),
              'table_manifest': str(TABLE.parent / 'table_manifest.json'), 'scores': {}}
    fig, ax = plt.subplots(2, 2, figsize=(11.69, 8.27), layout='constrained')
    fig.suptitle('Water230 | 2000 steps, 500 energy groups, 11×11 angles | paper T(E), no jump')
    for row, (name, prev, new, fluka) in zip(ax, pairs):
        result['scores'][name] = {}
        for label, y in (('old_sigma101', prev), ('fine_sigma101', new)):
            result['scores'][name][label] = {
                'absolute_MeV_per_cm': errors(y, fluka), 'each_peak_normalized_pp': errors(peak_norm(y), peak_norm(fluka)),
                'peak_bias_percent': float(100 * (y.max() / fluka.max() - 1)),
                'GPU_peak_depth_cm': float(x[y.argmax()]), 'FLUKA_peak_depth_cm': float(x[fluka.argmax()]),
            }
        result['scores'][name]['new_minus_old_absolute_MeV_per_cm'] = errors(new, prev)
        for a, convert, unit in ((row[0], lambda v: v, 'MeV/cm per primary'), (row[1], peak_norm, '% of own peak')):
            for y, label, style in ((fluka, 'FLUKA', 'k--'), (prev, 'Old sigma101', 'C1-'), (new, 'Fine sigma101', 'C0-')):
                a.plot(x, convert(y), style, label=label)
            a.set(xlim=(0, 40), xlabel='Depth (cm)', ylabel=unit, title=name)
            a.legend()
            a.grid(alpha=.25)
    fig.savefig(out / 'water230_fine_sigma101_idd.pdf')
    plt.close(fig)
    np.savetxt(out / 'water230_fine_sigma101_idd.csv', np.column_stack([x, *pairs[0][1:], *pairs[1][1:]]),
               comments='', delimiter=',', header='depth_cm,GPU_primary_old,GPU_primary_new,FLUKA_primary,'
               'GPU_total_old,GPU_total_new,FLUKA_total')
    write_json(out / 'water230_fine_sigma101_metrics.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {'sample': sample, 'table': prepare_table, 'gpu': gpu, 'report': report}
    parser.add_argument('stage', choices=[*stages, 'all', 'solve'])
    selected = parser.parse_args().stage
    if selected in ('all', 'solve'):
        if selected == 'all':
            sample()
        prepare_table()
        gpu()
        report()
    else:
        stages[selected]()
