#!/usr/bin/env python3
"""Compare identical-source Water230 angle grids and explicitly separate dose score scopes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np

from compare_water230_lineage_idd import DX, data
from run_water230_chart_deposition import SEEDS
from run_water230_full_fine_t import ROOT, digest, write

CASES = (11, 21)
RESULTS = ROOT/'results'
EVENTS = RESULTS/'water230-source-lineage-20261215/analysis'
COHORT = RESULTS/'water230-chart-deposition-20261215/full'
ARCHIVE = ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous'
OLD_PCG = ROOT/'eq112_113_weak_reference_secondary/water230_pcg_psi_order'
JOINT11 = RESULTS/'water230-joint-source-20261215'


def verify_grid_only_source_change(old, new):
    def same_after(name, pairs):
        a = (old/'src'/name).read_text()
        for before, after in pairs:
            assert a.count(before) == 1
            a = a.replace(before, after)
        assert a == (new/'src'/name).read_text(), name

    same_after('bfpm_solver.cu', (
        ('grid.Nmu!=11 || grid.Nom!=11', '(grid.Nmu!=11 && grid.Nmu!=21) || grid.Nmu!=grid.Nom'),
        ('grid.du-2./12', 'grid.du-2./(grid.Nmu+1)'),
        ('grid.dv-2./12', 'grid.dv-2./(grid.Nom+1)'),
        ('birth(joint_path,grid.Ng,n_angle,', 'birth(joint_path,grid.Ng,grid.Nmu,')))
    same_after('joint_birth_source.cuh', (
        ('int ng_,int na_,int ny_', 'int ng_,int angle_order,int ny_'),
        ('ng(ng_),na(na_),', 'ng(ng_),na(angle_order*angle_order),'),
        ('h[2]!=11 || h[3]!=11 || na!=121', 'h[2]!=angle_order || h[3]!=angle_order')))
    old_files = {p.relative_to(old):digest(p) for p in old.rglob('*') if p.is_file()}
    new_files = {p.relative_to(new):digest(p) for p in new.rglob('*') if p.is_file()}
    assert old_files.keys() == new_files.keys()
    assert {p.as_posix() for p in old_files if old_files[p] != new_files[p]} == {
        'src/bfpm_solver.cu', 'src/joint_birth_source.cuh'}


def read(path):
    return np.genfromtxt(path, delimiter=',', names=True)


def normalized(y):
    assert np.all(np.isfinite(y)) and y.max() > 0
    return np.maximum(y, 0) / y.max()


def errors(delta):
    assert delta.shape == (2000,) and np.all(np.isfinite(delta))
    return {'mae': float(np.abs(delta).mean()), 'rmse': float(np.sqrt(np.mean(delta**2)))}


def summary(x, y):
    i = np.argmax(y)
    return {'peak_MeV_per_cm': float(y[i]), 'peak_depth_cm': float(x[i]),
            'integral_MeV': float(y.sum()*DX)}


def metrics(x, y, f):
    return {**summary(x, y), 'absolute_MeV_per_cm': errors(y-f),
            'common_FLUKA_peak_pp': errors(100*(y-f)/f.max()),
            'each_own_peak_pp': errors(100*(normalized(y)-normalized(f)))}


def fluka():
    paths = {}
    stack = []
    for seed in SEEDS:
        folder = COHORT/str(seed)
        status = json.loads((folder/'status.json').read_text())
        path = folder/'dose.csv'
        assert status['dose_sha256'] == digest(path)
        assert status['histories'] == 200000 and status['seed'] == seed
        assert status['original_track_log_identical']
        paths[str(path)] = status['dose_sha256']
        d = read(path)
        assert len(d) == 4000
        stack.append({k: d[k].reshape(2000, 2).mean(axis=1) for k in d.dtype.names})
    for d in stack[1:]:
        np.testing.assert_array_equal(d['depth_cm'], stack[0]['depth_cm'])
    f = {k: np.array([d[k] for d in stack]) for k in stack[0]}
    f['nonprotons'] = f['total']-f['all_protons']
    f['excluded'] = f['nonprotons']+f['backward']+f['outside_chart']+f['cutoff']+f['other_protons_unmatched']
    f['matched'] = f['beam_primary']+f['chart']
    np.testing.assert_allclose(f['excluded']+f['matched'], f['total'], atol=4e-9, rtol=3e-7)
    # Use the exact complementary partition to avoid independent USRBIN rounding differences.
    f['excluded'] = f['total']-f['matched']
    assert f['excluded'].min() >= -4e-9
    return f, paths


def check_model_outputs(work, reuse_11):
    models = {}
    manifests = {}
    tables = {}
    inputs = {}
    runs = {}
    if reuse_11:
        verify_grid_only_source_change(JOINT11/'source',work/'angle21/source')
    for n in CASES:
        folder = (JOINT11 if n == 11 and reuse_11 else work/f'angle{n}')/'full'
        runs[n] = folder
        manifest = json.loads((folder/'run_manifest.json').read_text())
        t = folder.parent/'input/joint_source_manifest.json'
        table = json.loads(t.read_text())
        if n == 11 and reuse_11:
            replay = work/'angle11/input/joint_source.bin'
            assert digest(replay) == table['file_sha256']
        assert table.get('angular_grid',[11,11]) == [n,n]
        inputs[n] = t.with_name('joint_source.bin')
        assert manifest['joint_source_sha256'] == table['file_sha256'] == digest(t.with_name('joint_source.bin'))
        status = json.loads((folder/'status.json').read_text())
        assert len(status['pcg_audits']) == 2
        for audit in status['pcg_audits']:
            assert audit['grid'] == f'{n}x{n}' and float(audit['max_true_rel']) < 1e-9
            assert all(int(audit[k]) == 0 for k in ('significant_breakdown','significant_maxiter','over_1e-9'))
        sources = folder.parent/'source/src'
        assert all(digest(sources/k) == sha for k, sha in manifest['source_sha256'].items())
        assert digest(manifest['command'][0]) == manifest['binary_sha256']
        # data() verifies all signed completion outputs and aligns the depth centers.
        models[n] = data(folder)
        manifests[n] = manifest
        tables[n] = table
    cmd = [m['command'].copy() for m in manifests.values()]
    for n, c in zip(CASES, cmd):
        for flag, value in (('--nmu',n), ('--nom',n), ('--ny',14), ('--nz',14),
                            ('--ng',500), ('--time',40), ('--lx',40), ('--lu',2), ('--lv',2)):
            assert float(c[c.index(flag)+1]) == value
        assert int(c[1]) == 2000
        for flag in ('--nmu','--nom','--output-dir'):
            j = c.index(flag)
            del c[j:j+2]
    assert cmd[0][1:] == cmd[1][1:]
    a, b = (manifests[n] for n in CASES)
    shared = ('inputs_sha256','elastic_table_sha256')
    if not reuse_11:
        shared += ('binary_sha256','source_sha256')
    for key in shared:
        assert a[key] == b[key], key
    assert set(a['environment']) == set(b['environment'])
    for key in a['environment'].keys() - {'BFPN_JOINT_BIRTH_SOURCE'}:
        assert a['environment'][key] == b['environment'][key]
    def event_hashes(table):
        return {Path(k).name: v for k, v in table['input_manifests'].items()}

    assert len(event_hashes(tables[11])) == len(event_hashes(tables[21])) == 3
    assert event_hashes(tables[11]) == event_hashes(tables[21])
    for key in ('angle_edges_deg','angular_quadratures','parent_window','output_energy'):
        assert tables[11][key] == tables[21][key], key
    # Project the same energy/relative-angle law; only the angular tensors may change.
    blobs = [inputs[n].read_bytes() for n in CASES]
    for n, blob in zip(CASES, blobs):
        h = np.frombuffer(blob, dtype='<i4', count=6)
        assert tuple(h[:4]) == (812303,500,n,n)
    bands11, bands21 = [t['active_angular_intervals'] for t in tables.values()]
    assert set(bands11) <= set(bands21)
    for band in bands11:
        k = [24 + nband.index(band)*500*500*4 for nband in (bands11,bands21)]
        assert blobs[0][k[0]:k[0]+1000000] == blobs[1][k[1]:k[1]+1000000]
    return models, {str(n):{str(runs[n]/k):digest(runs[n]/k) for k in (
        'run_manifest.json','status.json','dose_components_audit.csv','secondary_score_partition.csv',
        'joint_birth_summary.json','ledger_summary.json')} for n in CASES}


def historical():
    pp, ss = [np.loadtxt(ARCHIVE/f'water_230_idd_{name}.txt') for name in ('primary_output','secondary_difference')]
    np.testing.assert_array_equal(pp[:,0],ss[:,0])
    fy = 1000*(pp[:,1]+ss[:,1])
    np.testing.assert_allclose(normalized(fy), ss[:,3], atol=1e-12, rtol=1e-12)
    runs = {n: np.loadtxt(OLD_PCG/f'angle{n}/fluka_S/idd_total_output.txt') for n in CASES}
    ref = (pp[:,0], fy)
    stats = {}
    for n, run in runs.items():
        x,y = run.T
        f = np.interp(x,ref[0],ref[1])
        stats[n] = metrics(x,y,f)
        stats[n]['each_own_peak_pp'] = errors(100*(normalized(y)-np.interp(x,ref[0],normalized(fy))))
    np.testing.assert_allclose([stats[n]['each_own_peak_pp']['mae'] for n in CASES], [.741452,1.300243], atol=5e-7, rtol=0)
    return ref, runs, stats


def plot(pdf, name, caption, ref, curves):
    fig, axes = plt.subplots(2, 2, figsize=(11.7,8.1), sharex='col', sharey='row', layout='constrained')
    fig.suptitle(name+'\n'+caption, fontsize=13)
    for row in range(2):
        for col in range(2):
            ax = axes[row,col]
            for (xx, yy), label, color, ls in zip((curves[11],curves[21],ref), ('11 × 11','21 × 21','FLUKA'),
                                                  ('#b34d22','#007b69','#242424'), ('-','-','--')):
                ax.plot(xx,normalized(yy) if row==0 else yy,label=label,color=color,ls=ls,lw=1.55)
            ax.set(xlim=(0,40) if col==0 else (30,35))
            if row==0:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.set_title(('Full depth','Bragg peak')[col])
            else:
                ax.set_xlabel('Depth (cm)')
            if col==0:
                ax.set_ylabel('Percent of own peak' if row==0 else 'MeV/cm per incident proton')
            ax.grid(alpha=.22)
    axes[0,0].legend(loc='upper left')
    pdf.savefig(fig)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--reuse-11',action='store_true',help='Use verified 40 cm 11x11 joint run and check that only grid support changed in source.')
    args = parser.parse_args()
    work = args.work.resolve()
    fseeds, sources = fluka()
    mean = {k: v.mean(axis=0) for k,v in fseeds.items()}
    x = mean['depth_cm']
    np.testing.assert_allclose(x, (np.arange(2000)+.5)*DX, atol=1e-12, rtol=0)
    rcpath = EVENTS/'prompt_recoil_depth.csv'
    rc = read(rcpath)
    np.testing.assert_allclose(rc['depth_center_cm'], (np.arange(80)+.5)*.5, atol=1e-12,rtol=0)
    prompt = np.repeat(rc['local_prompt_mev_cm'],25)
    stats = {'depth_bins': 2000, 'dx_cm': DX, 'FLUKA_total': summary(x,mean['total']),
             'fluka_dose_sha256': sources, 'prompt_recoil_sha256': digest(rcpath),
             'FLUKA_excluded_integrals_MeV': {k: summary(x,mean[k])['integral_MeV'] for k in
                 ('excluded','backward','outside_chart','cutoff','other_protons_unmatched','nonprotons')},
             'definitions': {
                 'hybrid_total': 'Model primary and accepted secondary continuous score + FLUKA complement of BEAMPART and accepted primary-101 proton deposition. No separate prompt recoil is added to this partition. This is not a model-only full dose.',
                 'model_partial': 'Model primary and accepted secondary continuous score + FLUKA measured immediate primary-101 recoil. Compared descriptively to FLUKA all-particle local deposition.',
                 'matched_cohorts': 'Model primary and accepted secondary continuous score vs FLUKA BEAMPART + accepted primary-101 protons. This isolates the replaced partition; FLUKA follows particles after birth regardless of angle or cutoff.',
                 'historical': 'Archived PCG total energy removal compared to archived FLUKA local deposition, using original coordinates. Not the joint source and not an independent local dose estimate.'}}
    models, stats['simulation_files_sha256'] = check_model_outputs(work,args.reuse_11)
    stats['reused_verified_11'] = args.reuse_11
    cols = {'depth_center_cm': x, **{f'FLUKA_{k}':v for k,v in mean.items() if k!='depth_cm'}, 'prompt_recoil_coarse': prompt}
    curves = {}
    for n, d in models.items():
        np.testing.assert_allclose(d['depth_cm'], x, atol=1e-11, rtol=0)
        p, s = d['primary'], d['secondary_continuous']
        matched = p+s
        partial = matched+prompt
        hybrid = matched+mean['excluded']
        # Absolute hybrid errors contain exactly the error on the replaced partition.
        np.testing.assert_allclose(hybrid-mean['total'], matched-mean['matched'], atol=1e-12, rtol=0)
        curves[n] = {'model_partial': partial,'hybrid_total': hybrid,'matched_cohorts': matched}
        stats[str(n)] = {k:metrics(x,y,mean['matched' if k=='matched_cohorts' else 'total']) for k,y in curves[n].items()}
        # Compare each grid to the same seed for the common-channel replacement.
        stats[str(n)]['hybrid_by_seed'] = {
            str(seed): metrics(x,matched+fseeds['excluded'][i],fseeds['total'][i]) for i,seed in enumerate(SEEDS)}
        cols.update({f'angle{n}_{k}':v for k,v in {**curves[n],'primary_continuous':p,'secondary_continuous':s}.items()})
    stats['21_minus_11_absolute_MeV_per_cm'] = errors(curves[21]['hybrid_total']-curves[11]['hybrid_total'])
    oldref, oldcurves, stats['historical'] = historical()
    out = work/'analysis'
    out.mkdir(exist_ok=True)
    np.savetxt(out/'dose_curves.csv',np.column_stack(list(cols.values())),delimiter=',',comments='',header=','.join(cols),fmt='%.15g')
    with PdfPages(out/'idd_joint_11_vs_21.pdf') as pdf:
        for key, title, caption in (
                ('hybrid_total','Water230 | Hybrid total local deposition','Model proton channels + FLUKA deposition for the omitted channels'),
                ('model_partial','Water230 | Partial deposition estimate','Model proton continuous score + measured prompt recoil, compared to full FLUKA'),
                ('matched_cohorts','Water230 | Matched proton cohorts','Continuous score against FLUKA beam + chart-selected direct protons')):
            plot(pdf,title,caption,(x,mean['matched' if key=='matched_cohorts' else 'total']),{n:(x,c[key]) for n,c in curves.items()})
        plot(pdf,'Water230 | Original PCG reference','Historical energy removal against archived FLUKA local deposition',oldref,{n:v.T for n,v in oldcurves.items()})
    write(out/'dose_metrics.json',stats)
    for n in CASES:
        print(n,json.dumps(stats[str(n)],indent=2),flush=True)


if __name__=='__main__':
    main()
