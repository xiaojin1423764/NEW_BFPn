"""One-factor primary controls; frozen verified PCG binary and nonuniform mesh.

These are sensitivity experiments, not calibrated physical replacements.
"""
import csv
import json
import os
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, digest, write
from diagnose_nonuniform_fluka_bias import stats
from analyze_water_dst import normalized

OUT = ROOT/'three_bias_sources_checked'
BASE = ROOT/'water230_nonuniform_primary_verified/n41_alpha3'
CASES = [('sigmaE_0p5', '--sigma-e', .5), ('sigmaE_1p5', '--sigma-e', 1.5),
         ('T_0p5', '--straggling-scale', .5), ('T_1p5', '--straggling-scale', 1.5),
         ('loss_0p8', '--sigma-loss-scale', .8), ('loss_1p2', '--sigma-loss-scale', 1.2)]


def run():
    OUT.mkdir(exist_ok=True)
    template = json.loads((BASE/'run_manifest.json').read_text())
    assert digest(template['command'][0]) == template['binary_sha256']
    for path, sha in template['inputs_sha256'].items():
        assert digest(path) == sha
    assert digest(template['stopping_table']) == template['stopping_table_sha256']
    for label, flag, value in CASES:
        folder = OUT/label
        if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
            continue
        folder.mkdir(exist_ok=True)
        command = template['command'].copy()
        command[command.index('--output-dir')+1] = str(folder)
        if flag in command:
            command[command.index(flag)+1] = str(value)
        else:
            command += [flag, str(value)]
        env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
        env.update(OPENBLAS_NUM_THREADS='1', BFPN_ANGLE_MESH_ALPHA='3')
        write(folder/'run_manifest.json', {**template, 'command': command,
              'environment': {'BFPN_ANGLE_MESH_ALPHA': '3'},
              'diagnostic_only': True, 'one_factor': {flag: value}})
        write(folder/'status.json', {'complete': False})
        start = time.monotonic()
        print('Start '+label, flush=True)
        with (folder/'run.log').open('w') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        assert len(d) == 2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
        audits = [dict(v.split('=', 1) for v in line.split() if '=' in v)
                  for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
        assert len(audits) == 2
        for a in audits:
            assert float(a['max_true_rel']) < 1e-9
            assert all(int(a[k]) == 0 for k in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'))
        write(folder/'status.json', {'complete': True, 'seconds': time.monotonic()-start,
              'pcg_audits': audits, 'dose_sha256': digest(folder/'dose_components_audit.csv')})
        print('Finish '+label, flush=True)


def analyze():
    ref = np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt')
    rows = []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), layout='constrained')
    for label, folder in [('baseline', BASE)]+[(c[0], OUT/c[0]) for c in CASES]:
        d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        x, raw = d['depth_cm'], d['primary_continuous']
        err = 100*(normalized(raw)-np.interp(x, ref[:, 0], normalized(ref[:, 1])))
        r = {'case': label, **stats(x, raw), 'full_mae_pp': float(abs(err).mean()),
             'full_rmse_pp': float(np.sqrt(np.mean(err**2))),
             'plateau_rmse_pp': float(np.sqrt(np.mean(err[(x>0)&(x<6)]**2)))}
        rows.append(r)
        for j, prefix in enumerate(('sigmaE', 'T_', 'loss')):
            if label == 'baseline' or label.startswith(prefix):
                axes[j, 0].plot(x, raw, label=label)
                axes[j, 1].plot(x, err, label=label)
    for j in range(3):
        axes[j, 0].plot(ref[:, 0], 1000*ref[:, 1], 'k--', label='FLUKA')
        axes[j, 0].set(xlim=(30, 34), ylabel='Primary MeV/cm')
        axes[j, 1].set(xlim=(0, 40), ylabel='Normalized error (pp)')
    for ax in axes.ravel():
        ax.grid(alpha=.25); ax.legend(); ax.set_xlabel('Depth cm')
    fig.savefig(OUT/'primary_sensitivity.pdf'); plt.close(fig)
    with (OUT/'primary_sensitivity.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write(OUT/'primary_summary.json', {'complete': True, 'metrics': rows,
          'scope': 'Water230 primary-only, no transverse transport; sinh41 alpha3, Nx2000 Ng500. One-factor diagnostic, not physical calibration.'})
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    run()
    analyze()
