#!/usr/bin/env python3
"""Calibrate Water sigma101 and its direct 101 source at 400 MeV, then replay Water230."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

import analyze_water230_source_lineage as lineage
import build_water230_joint_source as joint
import run_sigma101_material_cases as material
import run_water230_fine_sigma101_control as control
import run_water230_fine_sigma101_matched_source as matched
from run_water230_full_fine_t import digest
from run_water230_source_lineage import FLUKA, scorer

OUT = control.ROOT / 'results/water400-sigma101-water230-20261228'
BEAM, HISTORIES = 400, 500_000
SEEDS = (4140001, 4140002, 4140003, 4140004)
NG, H, EMIN = 800, .518, 1.0
CENTRES = EMIN + (np.arange(NG) + .5) * H
GPU_GROUPS = 500
TABLE = OUT / 'input/water400_sigma101_gpu500_cm_inverse.txt'
BIRTH = OUT / 'input/joint_source_angle11.bin'


def deck(seed):
    text = control.SOURCE_DECK.read_text()
    beam, = [line for line in text.splitlines() if line.startswith('BEAM ')]
    what2 = -control.sweep.momentum_fwhm_for_one_mev(BEAM)
    text = control.replace_once(text, beam, beam[:10] + f'{-BEAM / 1000:10.4f}{what2:10.7f}' + beam[30:])
    text = control.replace_once(text, 'Paper homogeneous water 230 MeV proton beam',
                                'Water400 calibration for primary removal and direct 101 births')
    text = control.replace_once(text, 'RPP world -100.0 100.0 -100.0 100.0 -100.0 100.0',
                                'RPP world -100.0 100.0 -100.0 100.0 -100.0 150.0')
    text = control.replace_once(text, 'RPP target -4 4 -4 4 0.0 40', 'RPP target -25 25 -25 25 0.0 120')
    # This is for interaction/path statistics, not an IDD reference run.
    text = '\n'.join(line for line in text.splitlines() if not line.startswith(('USRBIN ', 'AUXSCORE '))) + '\n'
    text, nr = re.subn(r'(?m)^(RANDOMIZ +1\.0 +)\d+$', rf'\g<1>{seed}', text)
    text, ns = re.subn(r'(?m)^START .+$', 'USERDUMP       100.0      49.0       0.0       1.0                    ELCONT\n'
                       f'START     {HISTORIES:10.1f}', text)
    assert nr == ns == 1
    return text


def sample_one(seed):
    out = OUT / 'fluka' / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    src = control.replace_once(scorer(HISTORIES), 'NBIN=500,', f'NBIN={NG},')
    src = control.replace_once(src, 'EMAX=260.0D0', f'EMAX={EMIN + NG*H:.1f}D0')
    status = out / 'manifest.json'
    for name, text in [('lineage.inp', deck(seed)), ('lineage.f', src)]:
        path = out / name
        if path.exists() and path.read_text() != text:
            raise RuntimeError(f'Cached input differs: {path}')
        path.write_text(text)
    if status.exists():
        return out
    env = dict(os.environ, FLUPRO=str(FLUKA), PATH=f'{FLUKA}/bin' + os.pathsep + os.environ['PATH'])
    print(f'START FLUKA Water400 seed {seed}: {HISTORIES} histories', flush=True)
    for stage, cmd in [('compile', ['fff', 'lineage.f']), ('link', ['lfluka', '-o', 'lineage_solver', 'lineage.o']),
                       ('run', ['rfluka', '-e', str(out / 'lineage_solver'), '-M', '1', 'lineage'])]:
        with (out / f'{stage}.log').open('w') as log:
            subprocess.run([str(FLUKA / 'bin' / cmd[0]), *cmd[1:]], cwd=out, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    actual = re.search(r'Total number of primaries run:\s*(\d+)', (out / 'lineage001.out').read_text())
    assert actual and int(actual[1]) == HISTORIES
    hashes = {f'lineage001_{tag}.csv': digest(out / f'lineage001_{tag}.csv') for tag in matched.TAGS}
    control.write_json(status, {'seed': seed, 'histories': HISTORIES, 'files': hashes,
                                'beam_MeV': BEAM, 'deck_sha256': digest(out / 'lineage.inp')})
    print(f'DONE FLUKA Water400 seed {seed}', flush=True)
    return out


def sample():
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        list(pool.map(sample_one, SEEDS))


def tables():
    lineage.CENTERS = CENTRES
    provenance, diagnostics, births, tallies = {}, [], [], []
    for seed in SEEDS:
        directory = OUT / 'fluka' / str(seed)
        samples, diag, _, path = lineage.read(directory)
        assert all(diag[k] == 0 for k in ('gen_101_ambiguous', 'gen_101_continuation',
                                          'stack_101_without_match', 'primary_restarts_after_101')), diag
        np.testing.assert_array_equal(path[:, 5], path[:, 6])
        keep = ((samples[:, 2] == 101) & (samples[:, 7] == 2) &
                (samples[:, 3] >= EMIN) & (samples[:, 3] < EMIN + GPU_GROUPS * H))
        births.append(samples[keep])
        tallies.append(path)
        diagnostics.append(diag)
        provenance[str(directory)] = digest(directory / 'manifest.json')
        print(f'AUDIT {seed}: {diag["events_101"]} primary 101 reactions; {keep.sum()} direct proton births in solver range', flush=True)
    path = np.sum(tallies, axis=0)
    length, count = path[:, 1], path[:, 5]
    measured = np.divide(count, length, out=np.full_like(length, np.nan), where=length > 0)
    se = np.divide(np.sqrt(count), length, out=np.full_like(length, np.nan), where=(count > 0) & (length > 0))
    reliable = (count >= 200) & (length > 0)
    assert reliable[np.argmin(abs(CENTRES - 400))]
    assert reliable[np.argmin(abs(CENTRES - 230))]
    assert reliable[:GPU_GROUPS].sum() >= 460
    sigma = np.where(reliable, measured, 0)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    full = TABLE.parent / 'water400_sigma101_800_cm_inverse.txt'
    np.savetxt(full, sigma, fmt='%.17g')
    np.savetxt(TABLE, sigma[:GPU_GROUPS], fmt='%.17g')
    np.savetxt(TABLE.parent / 'water400_sigma101_measurement.csv',
               np.column_stack((CENTRES - H/2, CENTRES + H/2, CENTRES, count, length, measured, se, reliable, sigma)),
               delimiter=',', comments='', header='E_lo_MeV,E_hi_MeV,E_mid_MeV,N101,L_cm,sigma101_measured_cm_inverse,'
               'counting_SE_cm_inverse,reliable,sigma101_used_cm_inverse')

    np.testing.assert_array_equal(joint.CENTERS, CENTRES[:GPU_GROUPS])
    source_samples = np.concatenate(births)
    k, cut, ek, coverage, _ = joint.energy(source_samples, length[:GPU_GROUPS])
    support = reliable[:GPU_GROUPS]
    k[:, :, ~support] = 0
    cut[:, ~support, :] = 0
    ek[:, ~support] = 0
    info = material.write_birth_table(BIRTH.parent, 11, k, cut, ek, coverage, acceptance_half_width=1.)
    before = json.loads((matched.OUT / 'gpu/run_manifest.json').read_text())
    old_birth = Path(before['environment']['BFPN_JOINT_BIRTH_SOURCE'])
    np.testing.assert_array_equal(matched.angular_block(BIRTH), matched.angular_block(old_birth))
    axis = np.genfromtxt(BIRTH.parent / 'birth_axial_angle11.csv', delimiter=',', names=True)
    assert np.all(axis['all_rate_per_cm'][~support] == 0)
    group = int(np.argmin(abs(CENTRES - 230)))
    control.write_json(TABLE.parent / 'table_manifest.json', {
        'incident_calibration_energy_MeV': BEAM, 'depth_of_water_calibration_slab_cm': 120,
        'histories_per_seed': HISTORIES, 'total_histories': HISTORIES * len(SEEDS), 'calibration_manifests': provenance,
        'scoring_range_MeV': [EMIN, EMIN + NG*H], 'groups': NG, 'group_width_MeV': H,
        'sigma_definition': 'Weighted primary ICODE 101 events divided by actual physical weighted primary path per group; '
                            'measured groups with fewer than 200 events are listed but not used.',
        'reliable_groups': int(reliable.sum()), 'reliable_group_centres_MeV': [float(CENTRES[reliable].min()), float(CENTRES[reliable].max())],
        'unreliable_group_centres_inside_support_MeV': CENTRES[(CENTRES >= min(CENTRES[reliable])) &
                                                               (CENTRES <= max(CENTRES[reliable])) & ~reliable].tolist(),
        'full_sigma101_sha256': digest(full), 'gpu_sigma101_sha256': digest(TABLE), 'gpu_energy_groups': GPU_GROUPS,
        'birth_source_definition': 'Direct new 101 proton births from the same Water400 histories. Nine-group '
                                   'path normalization and daughter/parent energy-ratio projection. '
                                   'Same angular matrix as the previous 500-group control; no old birth data.',
        'birth_samples_before_projection': len(source_samples), 'angular_projection': info,
        'angular_block_identical_to_previous_source': True, 'lineage_audits': diagnostics,
        'Water230_incident_group': {'index': group, 'centre_MeV': float(CENTRES[group]),
                                    'sigma101_cm_inverse': float(sigma[group]), 'counting_SE_cm_inverse': float(se[group]),
                                    'transportable_on_axis_birth_rate_per_cm': float(axis['transported_rate_per_cm'][group])},
    })
    print(f'TABLES ready: {reliable.sum()} reliable groups, sigma101(230.215 MeV)={sigma[group]:.8g} cm^-1', flush=True)


def gpu():
    previous = matched.OUT / 'gpu/run_manifest.json'
    before = json.loads(previous.read_text())
    manifest = TABLE.parent / 'table_manifest.json'
    provenance = json.loads(manifest.read_text())
    cmd = before['command'].copy()
    out = OUT / 'gpu'
    out.mkdir(parents=True, exist_ok=True)
    cmd[cmd.index('--output-dir') + 1] = str(out)
    assert cmd[1] == '2000' and [cmd[cmd.index(k) + 1] for k in ('--ng', '--nmu', '--nom', '--energy')] == ['500','11','11','230']
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(before['environment'])
    assert digest(cmd[0]) == before['solver_sha256'] and 'BFPN_PRIMARY_ELASTIC_JUMP' not in env
    env['BFPN_WATER230_PRIMARY_SIGMA101'] = str(TABLE)
    env['BFPN_JOINT_BIRTH_SOURCE'] = str(BIRTH)
    assert digest(TABLE) == provenance['gpu_sigma101_sha256']
    assert digest(BIRTH) == provenance['angular_projection']['sha256']
    control.write_json(out / 'run_manifest.json', {
        'comparison_manifest': str(previous), 'command': cmd,
        'environment': {k:v for k,v in env.items() if k.startswith('BFPN_')},
        'solver_sha256': before['solver_sha256'], 'sigma101_sha256': digest(TABLE), 'birth_source_sha256': digest(BIRTH),
        'inputs': str(manifest), 'T': before['T'], 'primary_elastic_jump': False,
    })
    logpath = out / 'run.log'
    print('START GPU: Water230 with Water400 sigma101 and matched 101 birth source', flush=True)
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

    def normal(y):
        return np.maximum(y, 0) * (100 / y.max())

    def errors(d):
        return {'mae': float(np.mean(abs(d))), 'rmse': float(np.sqrt(np.mean(d**2)))}

    original_file = matched.OUT / 'analysis/water230_fine_sigma101_matched_source_idd.csv'
    original = read(original_file)
    x = original['depth_cm']
    g = read(OUT / 'gpu/dose_components_audit.csv')
    s = read(OUT / 'gpu/secondary_score_partition.csv')
    audit = read(OUT / 'gpu/sigma101_coefficients.csv')
    np.testing.assert_array_equal(audit['primary_loss'], np.loadtxt(TABLE))
    for a in (g, s):
        np.testing.assert_allclose(a['depth_cm'] - .01, x, rtol=0, atol=2e-11)
    pairs = (
        ('Primary', original['GPU_primary_baseline'], original['GPU_primary_new_source'],
         g['primary_continuous'], original['FLUKA_primary']),
        ('Matched Total', original['GPU_total_baseline'], original['GPU_total_new_source'],
         g['primary_continuous'] + s['secondary_continuous'], original['FLUKA_total']),
    )
    result = {'comparison_curves': str(original_file), 'FLUKA_reference': str(control.REFERENCE_CSV), 'scores': {},
              'secondary_integral_MeV_per_incident': {
                  'Water230_baseline': float(.02 * np.sum(original['GPU_total_baseline'] - original['GPU_primary_baseline'])),
                  'Water255_fine_calibration': float(.02 * np.sum(original['GPU_total_new_source'] - original['GPU_primary_new_source'])),
                  'Water400_calibration': float(.02 * np.sum(s['secondary_continuous'])),
                  'FLUKA': float(.02 * np.sum(original['FLUKA_total'] - original['FLUKA_primary'])),
              }}
    out = OUT / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(11.69, 8.27), layout='constrained')
    fig.suptitle('Water230 | Water400 removal and 101 birth inputs | 500 groups, 11×11 angles, paper T(E), no jump')
    for row, (name, old, fine, new, fluka) in zip(ax, pairs):
        comparisons = (('Water230 baseline', old, 'C2:'), ('Water255 fine calibration', fine, 'C1--'),
                       ('Water400 calibration', new, 'C0-'))
        result['scores'][name] = {}
        for label, y, _ in comparisons:
            result['scores'][name][label] = {
                'absolute_MeV_per_cm': errors(y-fluka), 'each_peak_normalized_pp': errors(normal(y)-normal(fluka)),
                'peak_bias_percent': float(100*(y.max()/fluka.max()-1)),
                'GPU_peak_depth_cm': float(x[y.argmax()]), 'FLUKA_peak_depth_cm': float(x[fluka.argmax()]),
            }
        for a, convert, unit in ((row[0], lambda v: v, 'MeV/cm per primary'), (row[1], normal, '% of own peak')):
            a.plot(x, convert(fluka), 'k-', label='FLUKA')
            for label, y, style in comparisons:
                a.plot(x, convert(y), style, label=label)
            a.set(xlim=(0, 40), xlabel='Depth (cm)', ylabel=unit, title=name)
            a.legend()
            a.grid(alpha=.25)
    fig.savefig(out/'water230_water400_sigma101_idd.pdf')
    plt.close(fig)
    np.savetxt(out/'water230_water400_sigma101_idd.csv', np.column_stack([x,*pairs[0][1:],*pairs[1][1:]]),
               header='depth_cm,GPU_primary_old,GPU_primary_fine,GPU_primary_water400,FLUKA_primary,'
                      'GPU_total_old,GPU_total_fine,GPU_total_water400,FLUKA_total', delimiter=',', comments='')
    control.write_json(out/'water230_water400_sigma101_metrics.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {'sample': sample, 'tables': tables, 'gpu': gpu, 'report': report}
    parser.add_argument('stage', choices=[*stages, 'all', 'solve'])
    stage = parser.parse_args().stage
    if stage in ('all', 'solve'):
        if stage == 'all':
            sample()
        tables()
        gpu()
        report()
    else:
        stages[stage]()
