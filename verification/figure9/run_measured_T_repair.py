"""Isolated original-equation T repair using local increments, never IDD fitting."""
import csv
import json
import os
import subprocess
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_local_coefficient_audit import coefficients
from analyze_water_dst import normalized
from run_low_energy_stopping_audit import ROOT, digest, write

OUT = ROOT / 'measured_T_repair'
BASE = ROOT / 'original_equation_input_audit/pooled_g20_min11'
FREE = ROOT / 'local_coefficient_audit/pcg_controls/free_electron_absolute_T'
MOMENTS = ROOT / 'local_coefficient_audit/exact_mass/moments.csv'


def csvout(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare():
    OUT.mkdir(exist_ok=True)
    with MOMENTS.open() as f:
        raw = list(csv.DictReader(f))
    raw = [r for r in raw if r['material'] == 'water' and r['sample'] == 'no_nuclear']
    # First two seeds only; the third seed is independent validation, never input.
    training = [r for r in raw if int(r['seed']) in (1231207, 2231207)]
    training = [r for r in training if int(r['histories']) == max(
        int(v['histories']) for v in training
        if (v['energy'], v['seed']) == (r['energy'], r['seed']))]
    anchors = []
    for energy in sorted({float(r['energy']) for r in training}):
        rows = [r for r in training if float(r['energy']) == energy]
        thicknesses = sorted({float(r['thickness']) for r in rows})
        for policy, thickness in [('nominal', thicknesses[-1]), ('thin', thicknesses[0])]:
            chosen = [r for r in rows if float(r['thickness']) == thickness]
            assert len(chosen) == 2
            # Equal history counts in these independent seeds; no SE weighting.
            assert len({r['histories'] for r in chosen}) == 1
            ratio = np.mean([float(r['T_ratio']) for r in chosen])
            se = np.sqrt(sum((float(r['T_se'])/float(r['model_T']))**2 for r in chosen))/2
            anchors.append(dict(policy=policy, energy_MeV=energy, thickness_cm=thickness,
                                ratio=float(ratio), ratio_se=float(se),
                                histories=sum(int(r['histories']) for r in chosen),
                                seeds='1231207;2231207'))
    csvout(OUT/'local_anchors.csv', anchors)
    energy = np.linspace(1, 260, 10001)
    tables = {}
    for label, policy, delta in [('nominal', 'nominal', 0), ('thin', 'thin', 0),
                                 ('minus_2se', 'nominal', -2), ('plus_2se', 'nominal', 2)]:
        a = [r for r in anchors if r['policy'] == policy]
        scale = np.interp(energy, [r['energy_MeV'] for r in a],
                          [r['ratio'] + delta*r['ratio_se'] for r in a])
        assert np.isfinite(scale).all() and (scale > 0).all()
        table = OUT/f'{label}_T_scale.csv'
        np.savetxt(table, np.column_stack((energy, scale)), delimiter=',',
                   header='energy_MeV,scale', fmt='%.17g')
        tables[label] = table
    holdout = []
    a = [r for r in anchors if r['policy'] == 'nominal']
    for r in raw:
        if int(r['seed']) != 3231207:
            continue
        # Exclude shorter same-seed prefixes, retain both foil thicknesses.
        if int(r['histories']) != max(int(v['histories']) for v in raw
                if (v['energy'], v['seed'], v['thickness']) == (r['energy'], r['seed'], r['thickness'])):
            continue
        e = float(r['energy'])
        scale = np.interp(e, [v['energy_MeV'] for v in a], [v['ratio'] for v in a])
        predicted = float(coefficients(e)[1])*scale
        holdout.append(dict(energy_MeV=e, thickness_cm=float(r['thickness']),
                            seed=int(r['seed']), histories=int(r['histories']),
                            measured_T=float(r['T']), measured_se=float(r['T_se']),
                            predicted_T=predicted, fractional_error=predicted/float(r['T'])-1))
    assert len(holdout) == 4
    csvout(OUT/'heldout_local_validation.csv', holdout)
    write(OUT/'coefficient_manifest.json', dict(
        source_moments_sha256=digest(MOMENTS), training_seeds=[1231207,2231207],
        validation_seed=3231207, sample='Forward no_nuclear; includes delta-ray energy losses',
        rule='Local variance / actual path divided by original T; linear interpolation in energy. '
             'Endpoint ratios held constant below5 and above230 MeV (unvalidated extrapolation). '
             'No IDD values used. Thickest available foil is nominal; thinnest is a finite-thickness sensitivity control.',
        tables={k:dict(path=str(v), sha256=digest(v)) for k,v in tables.items()},
        scope='Original equation, original angular coefficient, measured inelastic sigma and same GETLET S; no elastic jumps.'))
    return tables


def run(label, table, steps=2000):
    folder = OUT/label
    folder.mkdir(exist_ok=True)
    base = json.loads((FREE/'run_manifest.json').read_text())
    cmd = base['command'].copy()
    cmd[1] = str(steps)
    at = cmd.index('--primary-straggling-absolute-table')
    cmd[at:at+2] = ['--primary-straggling-scale-table', str(table)]
    cmd[cmd.index('--output-dir')+1] = str(folder)
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1', BFPN_ANGLE_MESH_ALPHA='3', BFPN_FULL_MODEL_CAPTURE='1')
    manifest = dict(command=cmd, binary_sha256=digest(cmd[0]), table_sha256=digest(table),
                    environment={k:v for k,v in env.items() if k.startswith('BFPN_')},
                    base_manifest_sha256=digest(FREE/'run_manifest.json'))
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        assert json.loads((folder/'run_manifest.json').read_text()) == manifest
        return
    write(folder/'run_manifest.json', manifest)
    write(folder/'status.json', dict(complete=False))
    start = time.monotonic()
    print('Start', label, flush=True)
    with (folder/'run.log').open('w') as f:
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    dose = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    assert len(dose) == steps and all(np.isfinite(dose[k]).all() for k in dose.dtype.names)
    moments = np.memmap(folder/'primary_moments.bin', dtype='float64', mode='r', shape=(steps,500,8))
    assert np.isfinite(moments).all()
    audits = [dict(v.split('=',1) for v in line.split() if '=' in v)
              for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits) == 2
    for a in audits:
        assert float(a['max_true_rel']) < 1e-9
        assert all(int(a[k]) == 0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
    write(folder/'status.json', dict(complete=True, seconds=time.monotonic()-start, pcg_audits=audits,
          dose_sha256=digest(folder/'dose_components_audit.csv')))
    print('Finish', label, flush=True)


def report():
    reference = np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt')
    fresh = np.genfromtxt(ROOT/'consistent_source_primary_audit/fluka_matched_dose/matched_dose_MeV_per_cm.csv', delimiter=',', names=True)
    cases = [('original_T',BASE), ('free_T',FREE)] + [(name,OUT/name) for name in
             ('nominal','thin','minus_2se','plus_2se','nominal_dx_half')]
    rows = []
    fig, axes = plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    for label,folder in cases:
        assert json.loads((folder/'status.json').read_text())['complete']
        d = np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        x=d['depth_cm']; raw=d['primary_continuous']; y=normalized(raw)
        error=100*(y-np.interp(x,reference[:,0],normalized(reference[:,1])))
        ef=100*(y-np.interp(x,fresh['depth_cm'],normalized(fresh['beam_primary'])))
        n=len(x)
        m=np.memmap(folder/'primary_moments.bin',dtype='float64',mode='r',shape=(n,500,8))
        mass=.518*m[:,:,0].sum(axis=1)
        row=dict(case=label, peak_MeV_cm=float(raw.max()), peak_depth_cm=float(x[raw.argmax()]),
                 mae_pp=float(abs(error).mean()),rmse_pp=float(np.sqrt(np.mean(error**2))),
                 independent_mae_pp=float(abs(ef).mean()),independent_rmse_pp=float(np.sqrt(np.mean(ef**2))),
                 J_32p56=float(mass[round(32.56*n/40)-1]))
        rows.append(row)
        for ax,v in zip(axes,[raw,error,mass]): ax.plot(x,v,label=label)
    axes[0].plot(reference[:,0],1000*reference[:,1],'k--',label='FLUKA')
    axes[0].set(xlim=(28,34),ylabel='Primary MeV/cm',title='Unchanged dose definition')
    axes[1].set(xlim=(0,35),ylabel='Residual (pp)',title='Own-peak normalized IDD')
    axes[2].set(xlim=(28,34),ylabel='J mass',title='Primary survival')
    for ax in axes:
        ax.set_xlabel('Depth (cm)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(OUT/'repair_comparison.pdf');fig.savefig(OUT/'repair_comparison.png',dpi=160);plt.close(fig)
    csvout(OUT/'metrics.csv',rows)
    write(OUT/'summary.json',dict(complete=True,metrics=rows,
          scope='Water230 primary-only, no transverse, original equation; measured local T trial, not a locked baseline or total-dose validation.'))
    print(json.dumps(rows,indent=2),flush=True)


if __name__ == '__main__':
    tables=prepare()
    for label,table in tables.items(): run(label,table)
    run('nominal_dx_half',tables['nominal'],4000)
    report()
