#!/usr/bin/env python3
"""Re-score the fine sigma101 calibration histories for their matched 101 births."""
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
from run_water230_full_fine_t import digest
from run_water230_source_lineage import FLUKA, scorer

OUT = control.OUT / 'matched-source'
BIRTH = OUT / 'input/joint_source_angle11.bin'
TAGS = ('NUCLEAR_EVENTS', 'GEN_PROTONS', 'STACK_PROTONS', 'RESTART', 'PRIMARY_REMOVAL')


def replay(seed):
    original = control.OUT / 'fluka' / str(seed)
    out = OUT / 'fluka' / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    card = (original / 'sample.inp').read_text()
    source = control.replace_once(scorer(control.HISTORIES), 'NBIN=500,', f'NBIN={control.N_SCORE},')
    source = control.replace_once(source, 'EMIN=1.0D0, EMAX=260.0D0', 'EMIN=0.0D0, EMAX=260.0D0')
    manifest = out / 'manifest.json'
    for name, text in [('lineage.inp', card), ('lineage.f', source)]:
        path = out / name
        if path.exists() and path.read_text() != text:
            raise RuntimeError(f'Cached input differs: {path}')
        path.write_text(text)
    if manifest.exists():
        return out
    env = dict(os.environ, FLUPRO=str(FLUKA), PATH=f'{FLUKA}/bin' + os.pathsep + os.environ['PATH'])
    print(f'START FLUKA birth replay {seed}', flush=True)
    stages = [('compile', ['fff', 'lineage.f']), ('link', ['lfluka', '-o', 'lineage_solver', 'lineage.o']),
              ('run', ['rfluka', '-e', str(out / 'lineage_solver'), '-M', '1', 'lineage'])]
    for stage, cmd in stages:
        with (out / f'{stage}.log').open('w') as log:
            subprocess.run([str(FLUKA / 'bin' / cmd[0]), *cmd[1:]], cwd=out, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    count = re.search(r'Total number of primaries run:\s*(\d+)', (out / 'lineage001.out').read_text())
    assert count and int(count[1]) == control.HISTORIES
    files = {f'lineage001_{tag}.csv': digest(out / f'lineage001_{tag}.csv') for tag in TAGS}
    # Verify the added birth hooks did not alter any per-bin track or event tallies.
    identical = files['lineage001_PRIMARY_REMOVAL.csv'] == digest(original / 'sample001_PRIMARY_REMOVAL.csv')
    if not identical:
        raise RuntimeError(f'{seed}: the production scorer did not replay the calibration track history exactly')
    control.write_json(manifest, {'seed': seed, 'histories': control.HISTORIES, 'files': files,
                                  'deck_sha256': digest(out / 'lineage.inp'), 'identical_primary_tallies': identical})
    print(f'DONE FLUKA {seed}: primary tallies match byte for byte', flush=True)
    return out


def sample():
    with ThreadPoolExecutor(max_workers=len(control.SEEDS)) as pool:
        return list(pool.map(replay, control.SEEDS))


def angular_block(path):
    with open(path, 'rb') as f:
        magic, ng, nu, nv, bands, _ = np.fromfile(f, count=6, dtype='<i4')
        assert magic == 812303
        f.seek(4 * ng * ng * bands, 1)
        return np.fromfile(f, count=bands * (nu * nv)**2, dtype='<f4').reshape(bands, nu * nv, nu * nv)


def build_birth_source():
    # The lineage archives use the 0.125 MeV scorer; the kernel builder uses the
    # unchanged 0.518 MeV transport groups for both parent and child energy.
    lineage.CENTERS = (np.arange(control.N_SCORE) + .5) * (control.E_FINE_MAX / control.N_FINE)
    raw = np.genfromtxt(control.TABLE.parent / 'water_sigma101_gpu500_comparison.csv', delimiter=',', names=True)
    np.testing.assert_allclose(raw['E_mid_MeV'], joint.CENTERS, rtol=0, atol=1e-12)
    support = raw['new_value_used'] > 0
    np.testing.assert_array_equal(support, np.loadtxt(control.TABLE) > 0)
    paths, births, lineage_audits = {}, [], []
    for seed in control.SEEDS:
        directory = OUT / 'fluka' / str(seed)
        manifest = directory / 'manifest.json'
        assert json.loads(manifest.read_text())['identical_primary_tallies']
        data, diag, _, _ = lineage.read(directory)
        assert all(diag[k] == 0 for k in ('gen_101_ambiguous', 'gen_101_continuation',
                                          'stack_101_without_match', 'primary_restarts_after_101')), diag
        selection = ((data[:, 2] == 101) & (data[:, 7] == 2) &
                     (data[:, 3] >= joint.EMIN) & (data[:, 3] < control.E_FINE_MAX))
        births.append(data[selection])
        lineage_audits.append(diag)
        paths[str(directory)] = digest(manifest)
        print(f'LINEAGE {seed}: {selection.sum()} direct 101 births in the calibration window', flush=True)
    samples = np.concatenate(births)
    k, cut, ek, coverage, _ = joint.energy(samples, raw['L_cm'])
    # Match the valid parent-energy support of the new removal table, rather than
    # filling any unmeasured source rows with the old Water230 kernel.
    k[:, :, ~support] = 0
    cut[:, ~support, :] = 0
    ek[:, ~support] = 0
    BIRTH.parent.mkdir(parents=True, exist_ok=True)
    info = material.write_birth_table(BIRTH.parent, 11, k, cut, ek, coverage, acceptance_half_width=1.0)
    assert info['sha256'] == digest(BIRTH)
    old = json.loads((control.OUT / 'gpu/run_manifest.json').read_text())['environment']['BFPN_JOINT_BIRTH_SOURCE']
    np.testing.assert_array_equal(angular_block(BIRTH), angular_block(Path(old)))
    axis = np.genfromtxt(BIRTH.parent / 'birth_axial_angle11.csv', delimiter=',', names=True)
    assert np.all(axis['all_rate_per_cm'][~support] == 0)
    beam_group = int(np.argmin(abs(joint.CENTERS - 230)))
    control.write_json(BIRTH.parent / 'birth_manifest.json', {
        'calibration_beam_MeV': control.BEAM_MEV, 'calibration_bins': [0, control.E_FINE_MAX, control.N_FINE],
        'calibration_history_replay_manifests': paths, 'lineage_audits': lineage_audits,
        'accepted_direct_101_birth_records_before_angular_projection': len(samples),
        'gpu_energy_groups': joint.NG, 'gpu_group_width_MeV': joint.H, 'gpu_angles': [11, 11],
        'sigma101_path': str(control.TABLE), 'sigma101_sha256': digest(control.TABLE),
        'birth_source_construction': 'Only direct new protons from the initial beam proton ICODE 101. '
                                     'Normalize to the weighted path from the same replayed histories in the same '
                                     'nine-group parent window; keep the existing energy-ratio and angular projection. '
                                     'Zero source rows outside the measured removal-table support; no old source rows.',
        'beam_group': beam_group, 'beam_group_E_MeV': float(joint.CENTERS[beam_group]),
        'beam_group_axial_birth_rate_per_cm': {k: float(axis[k][beam_group]) for k in axis.dtype.names if k.endswith('rate_per_cm')},
        'angular_block_identical_to_previous_source': True,
        'angular_projection': info,
    })
    print(f'TABLE ready: {BIRTH}', flush=True)


def gpu():
    previous = control.OUT / 'gpu/run_manifest.json'
    prev = json.loads(previous.read_text())
    birth_manifest = BIRTH.parent / 'birth_manifest.json'
    bm = json.loads(birth_manifest.read_text())
    cmd = prev['command'].copy()
    out = OUT / 'gpu'
    out.mkdir(parents=True, exist_ok=True)
    cmd[cmd.index('--output-dir') + 1] = str(out)
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(prev['environment'])
    assert digest(control.TABLE) == prev['new_sigma101_sha256'] == bm['sigma101_sha256']
    assert digest(BIRTH) == bm['angular_projection']['sha256']
    assert digest(BIRTH) != digest(env['BFPN_JOINT_BIRTH_SOURCE'])
    assert digest(cmd[0]) == prev['solver_sha256'] and 'BFPN_PRIMARY_ELASTIC_JUMP' not in env
    env['BFPN_JOINT_BIRTH_SOURCE'] = str(BIRTH)
    control.write_json(out / 'run_manifest.json', {
        'comparison_manifest': str(previous), 'comparison_manifest_sha256': digest(previous),
        'command': cmd, 'environment': {k: v for k, v in env.items() if k.startswith('BFPN_')},
        'solver_sha256': prev['solver_sha256'], 'unchanged_sigma101_sha256': digest(control.TABLE),
        'new_birth_source_sha256': digest(BIRTH), 'birth_manifest': str(birth_manifest),
        'T': prev['T'], 'primary_elastic_jump': False,
    })
    logpath = out / 'run.log'
    print('START GPU: Water230, 2000 steps, 500 groups, 11x11, fine sigma101 + new matched 101 source', flush=True)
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

    def peak_norm(y):
        return 100 * np.maximum(y, 0) / y.max()

    def errors(d):
        return {'mae': float(np.mean(abs(d))), 'rmse': float(np.sqrt(np.mean(d**2)))}

    prev = read(control.OUT / 'analysis/water230_fine_sigma101_idd.csv')
    gout = OUT / 'gpu'
    g = read(gout / 'dose_components_audit.csv')
    s = read(gout / 'secondary_score_partition.csv')
    audit = read(gout / 'sigma101_coefficients.csv')
    np.testing.assert_array_equal(audit['primary_loss'], np.loadtxt(control.TABLE))
    x = prev['depth_cm']
    for d in (g, s):
        np.testing.assert_allclose(d['depth_cm'] - .01, x, rtol=0, atol=2e-11)
    np.testing.assert_allclose(g['primary_continuous'], prev['GPU_primary_new'], rtol=1e-9, atol=1e-9)
    pairs = (
        ('Primary', prev['GPU_primary_old'], prev['GPU_primary_new'], g['primary_continuous'], prev['FLUKA_primary']),
        ('Matched Total', prev['GPU_total_old'], prev['GPU_total_new'],
         g['primary_continuous'] + s['secondary_continuous'], prev['FLUKA_total']),
    )
    out = OUT / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    result = {'FLUKA_reference': str(control.REFERENCE_CSV), 'scores': {}, 'secondary_integral_MeV_per_incident': {
        'baseline': float(.02 * sum(prev['GPU_total_old'] - prev['GPU_primary_old'])),
        'fine_sigma_old_source': float(.02 * sum(prev['GPU_total_new'] - prev['GPU_primary_new'])),
        'fine_sigma_new_source': float(.02 * sum(s['secondary_continuous'])),
        'FLUKA': float(.02 * sum(prev['FLUKA_total'] - prev['FLUKA_primary'])),
    }}
    fig, ax = plt.subplots(2, 2, figsize=(11.69, 8.27), layout='constrained')
    fig.suptitle('Water230 | 500 energy groups and fine FLUKA sigma101 | paper T(E), no jump')
    for row, (name, original, previous, new, fluka) in zip(ax, pairs):
        result['scores'][name] = {}
        comparisons = (('baseline', original, 'C2:'), ('fine_sigma_old_source', previous, 'C1--'),
                       ('fine_sigma_new_source', new, 'C0-'))
        for label, y, _ in comparisons:
            result['scores'][name][label] = {
                'absolute_MeV_per_cm': errors(y - fluka),
                'each_peak_normalized_pp': errors(peak_norm(y) - peak_norm(fluka)),
                'peak_bias_percent': float(100 * (y.max() / fluka.max() - 1)),
                'GPU_peak_depth_cm': float(x[y.argmax()]), 'FLUKA_peak_depth_cm': float(x[fluka.argmax()]),
            }
        for a, convert, unit in ((row[0], lambda v: v, 'MeV/cm per primary'), (row[1], peak_norm, '% of own peak')):
            a.plot(x, convert(fluka), 'k-', label='FLUKA')
            for label, y, style in comparisons:
                a.plot(x, convert(y), style, label=label.replace('_', ' '))
            a.set(xlim=(0, 40), xlabel='Depth (cm)', ylabel=unit, title=name)
            a.legend()
            a.grid(alpha=.25)
    fig.savefig(out / 'water230_fine_sigma101_matched_source_idd.pdf')
    plt.close(fig)
    np.savetxt(out / 'water230_fine_sigma101_matched_source_idd.csv',
               np.column_stack([x, *pairs[0][1:], *pairs[1][1:]]), delimiter=',', comments='',
               header='depth_cm,GPU_primary_baseline,GPU_primary_old_source,GPU_primary_new_source,FLUKA_primary,'
                      'GPU_total_baseline,GPU_total_old_source,GPU_total_new_source,FLUKA_total')
    control.write_json(out / 'water230_fine_sigma101_matched_source_metrics.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {'sample': sample, 'table': build_birth_source, 'gpu': gpu, 'report': report}
    parser.add_argument('stage', choices=[*stages, 'solve', 'all'])
    stage = parser.parse_args().stage
    if stage in ('all', 'solve'):
        if stage == 'all':
            sample()
        build_birth_source()
        gpu()
        report()
    else:
        stages[stage]()
