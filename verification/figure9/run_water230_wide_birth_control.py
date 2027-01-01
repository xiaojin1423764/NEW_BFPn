#!/usr/bin/env python3
"""Replay the archived Water230 paper-T baseline, changing only birth acceptance."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

import build_water230_joint_source as joint
from compare_water230_joint_grid_dose import COHORT
from run_sigma101_material_cases import write_birth_table
from run_water230_chart_deposition import SEEDS
from run_water230_full_fine_t import ROOT, digest, write

OUT = ROOT / 'results/water230-wide-birth-control-20261228'
OLD = ROOT / 'results/water230-full-sigma101-20261227/angle11'
BASE = OLD / 'gpu/run_manifest.json'
REF = OLD / 'analysis/water230_11x11_full_sigma101_paper_T_matched_integral_idd.csv'
BIRTH = OUT / 'input/joint_source_angle11.bin'
NARROW = OUT / 'audit_narrow/joint_source_angle11.bin'


def read(p):
    return np.genfromtxt(p, delimiter=',', names=True)


def tables():
    before = json.loads(BASE.read_text())
    old = Path(before['environment']['BFPN_JOINT_BIRTH_SOURCE'])
    old_manifest = old.with_name('joint_source_manifest.json')
    meta = json.loads(old_manifest.read_text())
    assert digest(old) == before['joint_source_sha256'] == meta['file_sha256']
    rows = []
    for name, sha in meta['input_manifests'].items():
        p = Path(name)
        if not p.is_absolute():
            p = ROOT.parents[1] / p
        assert digest(p / 'manifest.json') == sha
        rows.append(joint.read(p))
        print(f'Loaded original Water230 birth data: {p.name}', flush=True)
    np.testing.assert_equal([r[1] for r in rows], meta['seeds'])
    path = np.sum([r[3][:, 1] for r in rows], axis=0)
    k, cut, ek, coverage, _ = joint.energy(np.concatenate([r[0] for r in rows]), path)
    for half_width, p in ((1., NARROW), (2., BIRTH)):
        p.parent.mkdir(parents=True, exist_ok=True)
        info = write_birth_table(p.parent, 11, k, cut, ek, coverage, acceptance_half_width=half_width)
        write(p.parent / 'projection.json', {**info, 'source_manifest_sha256': digest(old_manifest)})
    audit_tables()


def kernel_arrays(path):
    with path.open('rb') as f:
        header = np.fromfile(f, dtype='<i4', count=6)
        magic, g, nu, nv, bands, fields = header
        assert magic == 812303
        energy = np.fromfile(f, dtype='<f4', count=int(g*g*bands))
        angle = np.fromfile(f, dtype='<f4', count=int((nu*nv)**2*bands))
        rate = np.fromfile(f, dtype='<f8')
        assert len(rate) == 2*g*nu*nv*fields
    return header, energy, angle, rate


def audit_tables():
    before = json.loads(BASE.read_text())
    old = Path(before['environment']['BFPN_JOINT_BIRTH_SOURCE'])
    old_manifest = old.with_name('joint_source_manifest.json')
    meta = json.loads(old_manifest.read_text())
    assert digest(old) == before['joint_source_sha256'] == meta['file_sha256']
    inputs = {str(h): json.loads((p.parent / 'projection.json').read_text()) for h,p in ((1.,NARROW),(2.,BIRTH))}
    for h,p in ((1.,NARROW),(2.,BIRTH)):
        assert inputs[str(h)]['sha256'] == digest(p)
        assert inputs[str(h)]['source_manifest_sha256'] == digest(old_manifest)
    orig, rebuilt = (kernel_arrays(p) for p in (old, NARROW))
    for a,b in zip(orig[:3], rebuilt[:3]):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(orig[3],rebuilt[3],rtol=1e-14,atol=1e-15)
    assert digest(BIRTH) != digest(old)
    narrow, wide = (read(p.parent / 'birth_axial_angle11.csv') for p in (NARROW, BIRTH))
    for key in ('energy_MeV', 'nearby_births', 'sample_path_cm'):
        np.testing.assert_array_equal(wide[key], narrow[key])
    for key in ('all_rate_per_cm', 'all_birth_energy_MeV_per_cm', 'cutoff_rate_per_cm', 'backward_rate_per_cm'):
        np.testing.assert_allclose(wide[key], narrow[key], rtol=0, atol=1e-14)
    assert np.all(wide['transported_rate_per_cm'] >= narrow['transported_rate_per_cm'] - 1e-14)
    g = int(np.argmin(abs(wide['energy_MeV']-230)))
    rates = {key: [float(v[key][g]) for v in (narrow, wide)] for key in
             ('transported_rate_per_cm', 'transported_birth_energy_MeV_per_cm')}
    write(BIRTH.parent / 'birth_manifest.json', {'base_source_manifest': str(old_manifest), 'original_history_manifests': meta['input_manifests'],
          'narrow_transport_matrices_exactly_reproduced': True, 'narrow_rate_max_roundoff': float(abs(orig[3]-rebuilt[3]).max()),
          'projection': inputs, 'beam_group_MeV': float(wide['energy_MeV'][g]),
          'rates_narrow_then_wide': rates, 'fixed_transport_half_width': 1.0,
          'projection_note': 'The extra accepted births are pushed to the nearest interior nodes when outside the node mesh.'})
    print('Finished angle-only source rebuild:', rates, flush=True)


def gpu():
    before = json.loads(BASE.read_text())
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(before['environment'])
    sigma = Path(env['BFPN_WATER230_PRIMARY_SIGMA101'])
    assert digest(sigma) == before['sigma101_sha256'] and not any('JUMP' in k for k in env if k.startswith('BFPN_'))
    manifest = json.loads((BIRTH.parent / 'birth_manifest.json').read_text())
    assert manifest['narrow_transport_matrices_exactly_reproduced'] and digest(BIRTH) == manifest['projection']['2.0']['sha256']
    env['BFPN_JOINT_BIRTH_SOURCE'] = str(BIRTH)
    cmd = before['command'].copy()
    out = OUT / 'gpu'
    out.mkdir(parents=True, exist_ok=True)
    cmd[cmd.index('--output-dir')+1] = str(out)
    write(out / 'run_manifest.json', {'base_manifest': str(BASE), 'command': cmd,
          'environment': {k:v for k,v in env.items() if k.startswith('BFPN_')}, 'solver_sha256': digest(cmd[0]),
          'sigma101_sha256': digest(sigma), 'joint_source_sha256': digest(BIRTH), 'T': before['T'], 'primary_elastic_jump': False})
    with (out / 'run.log').open('w') as log:
        print('START Water230: only the 101 birth acceptance was expanded to [-2,2]^2.', flush=True)
        subprocess.run(['stdbuf','-oL',*cmd], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    log = (out/'run.log').read_text()
    assert 'Step 2000, t = 40/40' in log and 'Solver completed.' in log


def wide_fluka():
    work = OUT / 'fluka_wide'
    if not all((work / str(seed) / 'status.json').exists() for seed in SEEDS):
        return None
    tallies, manifests = [], {}
    for seed in SEEDS:
        folder = work / str(seed)
        meta = json.loads((folder / 'status.json').read_text())
        baseline = COHORT / str(seed)
        old = json.loads((baseline / 'status.json').read_text())
        assert meta['seed'] == old['seed'] == seed and meta['histories'] == old['histories'] == 200000
        assert meta['original_track_log_identical'] and meta['acceptance_half_width'] == 2
        assert digest(folder / 'lineage.inp') == digest(baseline / 'lineage.inp')
        a,b = (read(p / 'dose.csv') for p in (folder,baseline))
        assert meta['dose_sha256'] == digest(folder / 'dose.csv') and old['dose_sha256'] == digest(baseline / 'dose.csv')
        for k in ('depth_cm','beam_primary','primary101','backward','cutoff','remaining_protons'):
            np.testing.assert_array_equal(a[k],b[k])
        assert np.all(a['chart'] >= b['chart'] - 1e-9)
        np.testing.assert_allclose(a['chart'] + a['outside_chart'],b['chart'] + b['outside_chart'],rtol=3e-7,atol=2e-9)
        tallies.append(a)
        manifests[str(folder)] = digest(folder / 'status.json')
    x = tallies[0]['depth_cm'].reshape(-1,2).mean(axis=1)
    p,s = (np.mean([a[k].reshape(-1,2).mean(axis=1) for a in tallies],axis=0) for k in ('beam_primary','chart'))
    np.savetxt(work/'curves.csv', np.column_stack((x,p,s,p+s)), delimiter=',', comments='',
               header='depth_cm,FLUKA_primary,FLUKA_secondary,FLUKA_total')
    write(work/'curve_manifest.json',{'scoring': 'Beam primary + direct 101 secondary protons born forward, E >= 1 MeV, |u|,|v| <= 2',
          'seed_manifests':manifests,'csv_sha256':digest(work/'curves.csv')})
    return work/'curves.csv'


def report():
    import matplotlib.pyplot as plt
    norm = lambda y: 100 * np.maximum(y, 0) / max(y)
    ref = read(REF)
    x = ref['depth_cm']
    g = read(OUT / 'gpu/dose_components_audit.csv')
    s = read(OUT / 'gpu/secondary_score_partition.csv')
    for a in (g,s):
        np.testing.assert_allclose(a['depth_cm'] - .01, x, rtol=0, atol=2e-11)
    for key in ('sigma101_coefficients.csv', 'stopping_faces_audit.csv', 'straggling_audit.csv'):
        assert digest(OUT / 'gpu' / key) == digest(OLD / 'gpu' / key), key
    fp, rp = ref['FLUKA_primary'], ref['GPU_primary_continuous']
    ft, rt = ref['FLUKA_primary_plus_matched_secondary'], ref['GPU_primary_plus_secondary_continuous']
    p, sec = g['primary_continuous'], s['secondary_continuous']
    np.testing.assert_allclose(p, rp, rtol=1e-10, atol=1e-10)
    total = p+sec
    fw = wide_fluka()
    choices = [('FLUKA (birth acceptance ±1)', fp, ft)]
    if fw is not None:
        wf = read(fw)
        np.testing.assert_allclose(wf['depth_cm'], x, rtol=0, atol=2e-11)
        np.testing.assert_allclose(wf['FLUKA_primary'], fp, rtol=3e-7, atol=2e-8)
        choices.append(('FLUKA (birth acceptance ±2)', wf['FLUKA_primary'], wf['FLUKA_total']))
    out = OUT / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    metrics = {'archived_reference_csv': str(REF), 'primary_max_difference_MeV_per_cm': float(abs(p-rp).max()),
               'birth_manifest': str(BIRTH.parent / 'birth_manifest.json'), 'comparisons': {},
               'secondary_integral_MeV_per_incident': {'GPU narrow': float(.02 * (rt-rp).sum()), 'GPU wide': float(.02 * sec.sum())}}
    for name, h, t in choices:
        metrics['secondary_integral_MeV_per_incident'][name] = float(.02 * (t-h).sum())
        metrics['comparisons'][name] = {}
        for key, y, f in [('Primary',p,h), ('Total narrow',rt,t), ('Total wide',total,t)]:
            normalized, absolute = norm(y)-norm(f), y-f
            errors = lambda d: {'mae':float(abs(d).mean()),'rmse':float(np.sqrt(np.mean(d*d)))}
            metrics['comparisons'][name][key] = {'own_peak_normalized_pp':errors(normalized), 'raw_MeV_per_cm':errors(absolute),
              'raw_peak_bias_percent':float(100*(max(y)/max(f)-1)), 'GPU_peak_depth_cm':float(x[y.argmax()]),
              'FLUKA_peak_depth_cm':float(x[f.argmax()])}
    fig, ax = plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
    fig.suptitle('Water230 | archived sigma101 and paper T | varying only the birth angle acceptance')
    for a, title, conv, runs in (
        (ax[0,0], 'Primary (continuous)', lambda y:y, [('GPU: both runs',p,'C0-')]+[(name,h,'k--') for name,h,_ in choices[:1]]),
        (ax[0,1], 'Secondary (continuous)', lambda y:y, [('GPU ±1',rt-rp,'C1:'),('GPU ±2',sec,'C0-')]+[(name,t-h,k) for (name,h,t),k in zip(choices,('k--','C2-.'))]),
        (ax[1,0], 'Total (continuous)', lambda y:y, [('GPU ±1',rt,'C1:'),('GPU ±2',total,'C0-')]+[(name,t,k) for (name,_,t),k in zip(choices,('k--','C2-.'))]),
        (ax[1,1], 'Total (own peak = 100%)', norm, [('GPU ±1',rt,'C1:'),('GPU ±2',total,'C0-')]+[(name,t,k) for (name,_,t),k in zip(choices,('k--','C2-.'))]),
    ):
        for label, y, style in runs:
            a.plot(x, conv(y), style, label=label)
        a.set(xlim=(0,40),xlabel='Depth (cm)',title=title,ylabel='% of own peak' if conv is norm else 'MeV/cm per incident proton')
        a.legend(); a.grid(alpha=.25)
    fig.savefig(out/'water230_wide_birth_idd.pdf')
    plt.close(fig)
    cols = [x,p,fp,rt-rp,sec,rt,total,ft]
    header = 'depth_cm,GPU_primary,FLUKA_primary,GPU_secondary_narrow,GPU_secondary_wide,GPU_total_narrow,GPU_total_wide,FLUKA_total_narrow'
    if fw is not None:
        cols.append(choices[1][2]); header += ',FLUKA_total_wide'
    np.savetxt(out/'water230_wide_birth_idd.csv', np.column_stack(cols), delimiter=',', comments='', header=header)
    write(out/'water230_wide_birth_metrics.json', metrics)
    print(json.dumps(metrics,indent=2), flush=True)


if __name__ == '__main__':
    stages = {'tables':tables,'gpu':gpu,'report':report}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['all','resume',*stages])
    stage = parser.parse_args().stage
    plan = stages.values() if stage == 'all' else ((audit_tables,gpu,report) if stage == 'resume' else [stages[stage]])
    for f in plan:
        f()
