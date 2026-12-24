#!/usr/bin/env python3
"""Replay the original cross section and secondary source for the four 180 MeV runs."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from run_sigma101_180_cuboid import CASES, NX, OUT as NEW, name
from run_sigma101_material_cases import DENSITY, ROOT, digest, write
from run_sigma101_secondary_dose_cuboid import read
from run_water230_peak_elastic import check_ledgers

OUT = ROOT/'results/sigma101-cuboid-180mev-source-loss-20261222'
SWITCHES = ('BFPN_WATER230_PRIMARY_SIGMA101', 'BFPN_JOINT_BIRTH_SOURCE')
FIELDS = ('secondary_birth', 'signed_primary_loss', 'source_plus_primary_loss', 'signed_secondary_loss')
UNITS = 'MeV per incident proton per cm'


def original_command(new, old, steps):
    p = new/'run_manifest.json'
    meta = json.loads(p.read_text())
    assert json.loads((new/'status.json').read_text())['complete']
    for f, sha in meta['input_sha256'].items():
        assert digest(f) == sha, f
    cmd = meta['command'].copy()
    assert digest(cmd[0]) == meta['binary_sha256']
    for option, value in (('--output-dir', str(old)), ('--time', str(.02*steps))):
        cmd[cmd.index(option)+1] = value
    # Both 101 options must have been active in the archived solution.
    assert all(k in meta['environment'] for k in SWITCHES)
    env = {k:v for k,v in meta['environment'].items() if k not in SWITCHES}
    baseline_data = Path(cmd[cmd.index('--data')+1])
    source_data = Path(cmd[cmd.index('--secondary-data')+1]) if '--secondary-data' in cmd else baseline_data
    files = {str(f): digest(f) for folder in (baseline_data, source_data) for f in sorted(folder.glob('*.txt'))}
    files.update(meta['input_sha256'])
    return dict(command=cmd, environment=env, binary_sha256=digest(cmd[0]),
                reference_new=str(new), reference_new_manifest_sha256=digest(p), input_sha256=files,
                switches_disabled=list(SWITCHES), secondary_source_data=str(source_data)), baseline_data, source_data


def old_run(new, old, steps):
    old.mkdir(parents=True, exist_ok=True)
    status_file = old/'status.json'
    manifest, data, source_data = original_command(new, old, steps)
    manifest_file = old/'run_manifest.json'
    same_run = manifest_file.exists() and json.loads(manifest_file.read_text()) == manifest
    log_file = old/'run.log'
    if same_run and status_file.exists():
        s = json.loads(status_file.read_text())
        if s.get('complete') and s.get('steps') == steps and all(digest(old/f) == h for f,h in s['sha256'].items()):
            return
    write(manifest_file, manifest)
    write(status_file, dict(complete=False, steps=steps))
    # Revalidate an existing finished solve if the process stopped after writing
    # all outputs but before committing its completion marker.
    finished = same_run and log_file.exists() and 'copy out ' in log_file.read_text()
    if not finished:
        with log_file.open('w') as log:
            subprocess.run(['stdbuf','-oL',*manifest['command']], cwd=ROOT,
                           env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}, **manifest['environment']},
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    c = read(old/'sigma101_coefficients.csv')
    ct = np.loadtxt(data/'cross_total.txt')
    for key in ('primary_loss', 'secondary_loss'):
        np.testing.assert_array_equal(c[key], ct)
    np.testing.assert_array_equal(c['old_source'], np.loadtxt(source_data/'cross_total.txt'))
    assert len(read(old/'dose_components_audit.csv')) == steps
    np.testing.assert_array_equal(read(old/'weak_source_energy_audit.csv')['sigma'], c['old_source'])
    assert not (old/'joint_birth_ledger.csv').exists()
    check_ledgers(old, steps, 'BFPN_PRIMARY_ELASTIC_JUMP' in manifest['environment'])
    write(status_file, dict(complete=True, steps=steps, sha256={f:digest(old/f) for f in
          ('binned_ledger.csv','cn_energy_ledger.csv','sigma101_coefficients.csv','dose_components_audit.csv')}))


def load(folder, material, steps, joint):
    a = read(folder/'binned_ledger.csv')[:steps]
    dx = .02
    x = dx * (np.arange(steps)+.5)
    np.testing.assert_allclose(a['depth_cm'], x+dx/2, atol=2e-11, rtol=0)
    src = a['source_injection']/dx
    p = -a['primary_catastrophic']/dx
    s = -a['secondary_catastrophic']/dx
    cn = read(folder/'cn_energy_ledger.csv')[:4*steps]
    np.testing.assert_allclose(cn['dt'], dx/2, atol=2e-14, rtol=0)
    np.testing.assert_allclose(src, cn['source_energy'].reshape(-1,4)[:,[1,3]].mean(axis=1), atol=2e-13, rtol=1e-14)
    assert src.max() > 0 and p.min() < 0
    if joint:
        j = read(folder/'joint_birth_ledger.csv')[:2*steps]
        np.testing.assert_allclose(src, j['gpu_E'].reshape(-1,2).mean(axis=1), atol=2e-13, rtol=1e-13)
    # Independent endpoint score cross-check: the sign is negative in the RHS.
    dose = read(folder/'dose_components_audit.csv')[:steps]
    part = read(folder/'secondary_score_partition.csv')[:steps]
    rho = DENSITY[material]
    ep = -rho*(dose['primary_material'] - dose['primary_continuous'])
    es = -rho*(part['secondary_material'] - part['secondary_continuous'])
    return x, np.stack([src, p, src+p, s]), (ep, es)


def save_case(base, case, old, new, steps, *, case_name=None):
    key = case_name or name(case)
    x, before, before_end = load(old, case[0], steps, False)
    xx, after, after_end = load(new, case[0], steps, True)
    np.testing.assert_array_equal(x, xx)
    dest = base/key
    cols = ['depth_center_cm','depth_right_cm', *[f'{label}_{term}_MeV_per_cm'
            for label in ('old','new','delta') for term in FIELDS],
            'old_endpoint_signed_primary_loss_MeV_per_cm','old_endpoint_signed_secondary_loss_MeV_per_cm',
            'new_endpoint_signed_primary_loss_MeV_per_cm','new_endpoint_signed_secondary_loss_MeV_per_cm']
    values = np.column_stack((x, x+.01, before.T, after.T, (after-before).T, *before_end, *after_end))
    np.savetxt(dest/'source_loss_depth.csv', values, delimiter=',', comments='', header=','.join(cols))
    rows = []
    for term, b, a in zip(FIELDS, before, after):
        ib, ia = (float(.02*y.sum()) for y in (b,a))
        rows.append(dict(case=key, term=term, old_integral_MeV=ib, new_integral_MeV=ia,
                         new_minus_old_MeV=ia-ib, relative_change_percent=100*(ia-ib)/abs(ib) if ib else '',
                         max_abs_depth_change_MeV_per_cm=float(np.max(abs(a-b)))))
    return rows, (case,x,before,after)


def make_pdf(out, data, *, beam_mev=180, summary=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    target = out/f'source_loss_{beam_mev}MeV.pdf'
    temp = out/f'source_loss_{beam_mev}MeV.tmp.pdf'
    titles = ('Secondary birth energy', 'Signed primary collision term', 'Birth + signed primary collision term',
              'Signed secondary collision term (unchanged transport coefficient)')
    with PdfPages(temp) as pdf:
        if summary is not None:
            summary(pdf)
        for index, title in enumerate(titles):
            fig, axs = plt.subplots(2,2, figsize=(11,8), layout='constrained')
            for ax in axs.flat:
                ax.set_visible(False)
            for (case,x,before,after), ax in zip(data, axs.flat):
                ax.set_visible(True)
                ax.plot(x,before[index], color='#0072B2', label=r'Original: $\sigma_{c,t}$ + original births')
                ax.plot(x,after[index], '--', color='#D55E00', label=r'101: $\sigma_{101}$ + 101 births')
                ax.set(title=f'{case[0].title()} | width from {case[1]} MeV template', xlim=(0,40),
                       xlabel='Depth (cm)',ylabel=UNITS)
                ax.grid(alpha=.2)
            handles, labels = axs.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='outside lower center', ncols=2)
            fig.suptitle(f'{beam_mev} MeV cuboid: {title}')
            pdf.savefig(fig)
            plt.close(fig)
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--steps', type=int, default=NX)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    status = out/'queue_status.json'
    completed, curves, rows = [], [], []
    try:
        for case in CASES:
            key = name(case)
            write(status, dict(state='gpu',current=key,completed=completed,steps=args.steps))
            print(f'Original pair: {key}',flush=True)
            new = NEW/key/'gpu'
            old = out/key/'old_gpu'
            old_run(new, old, args.steps)
            tab, curve = save_case(out, case, old, new, args.steps)
            rows.extend(tab)
            curves.append(curve)
            temp = out/'integrals.tmp.csv'
            with temp.open('w', newline='') as f:
                w = csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            temp.replace(out/'integrals.csv')
            completed.append(key)
            write(status, dict(state='summarizing',current=key,completed=completed,steps=args.steps))
            make_pdf(out, curves)
            print(f'Verified {key}: {tab}', flush=True)
        write(status, dict(state='complete',completed=completed,steps=args.steps))
    except Exception as exc:
        write(status, dict(state='failed',current=key,completed=completed,steps=args.steps,error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
