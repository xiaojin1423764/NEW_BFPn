#!/usr/bin/env python3
"""Extend the 700-group Water sweep through the 280 and 330 MeV distal falloffs."""
import csv
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import run_water_energy_sweep as sweep

OUT = sweep.OUT / 'extended_depth_66cm'
BEAMS = (280, 330)
DEPTH = 66
STEPS = DEPTH * 50
X = (np.arange(STEPS) + .5) * .02
SEEDS = {beam: tuple(3400000 + beam * 10 + i for i in (1, 2)) for beam in BEAMS}


def configure_fluka():
    sweep.configure()
    original = sweep.sigma.deck

    def extended(case, beam, seed, histories):
        text = original(case, beam, seed, histories)
        text, targets = re.subn(r'(?m)^(RPP target -4 4 -4 4 0\.0 )40$',
                                rf'\g<1>{DEPTH}', text)
        text, maxima = re.subn(r'(?m)^(USRBIN +10\.0 +DOSE +-\d+\.0 +4\.0 +4\.0) +40\.0',
                               lambda m: m[1] + f'{DEPTH:10.1f}', text)
        text, bins = re.subn(r'(?m)^(USRBIN +-4\.0 +-4\.0 +0\.0 +1 +1) +4000&$',
                             lambda m: m[1] + f'{2*STEPS:10d}&', text)
        if (targets, maxima, bins) != (1, 9, 9):
            raise ValueError('Expected one slab and nine USRBIN dose tallies')
        return text

    sweep.sigma.deck = extended


def reference(beam, seed):
    folder = OUT / 'fluka' / f'water{beam}' / str(seed)
    return sweep.sigma.fluka_one(('water230', beam, seed, sweep.HISTORIES, folder), depth_bins=2 * STEPS)


def gpu_run(beam, old):
    folder = OUT / 'gpu' / f'water{beam}'
    folder.mkdir(parents=True, exist_ok=True)
    cmd = old['command'][:]
    cmd[1] = str(STEPS)
    for key, val in (('--time', DEPTH), ('--lx', DEPTH), ('--energy', beam), ('--output-dir', folder)):
        cmd[cmd.index(key)+1] = str(val)
    run_env = {k: v for k, v in old['environment'].items() if k != 'BFPN_NUMBER_AUDIT'}
    assert '--eq15-straggling' in cmd and '--straggling-table' not in cmd
    assert not old['primary_elastic_jump'] and 'BFPN_PRIMARY_ELASTIC_JUMP' not in run_env
    for key, hash_key in (('BFPN_WATER230_PRIMARY_SIGMA101','sigma101_sha256'),
                          ('BFPN_JOINT_BIRTH_SOURCE','matched_101_birth_sha256')):
        from pathlib import Path
        assert sweep.digest(Path(run_env[key])) == old[hash_key]
    manifest = {k: v for k, v in old.items() if k != 'primary_crossing_audit_steps'}
    manifest.update(case=f'water{beam}', beam_energy_MeV=beam, command=cmd,
                    environment=run_env, depth_cm=DEPTH, depth_steps=STEPS)
    log = folder / 'run.log'
    manifest_path = folder / 'run_manifest.json'
    if (folder / 'complete').is_file() and json.loads(manifest_path.read_text()) == manifest:
        return folder
    if (folder / 'complete').exists():
        (folder / 'complete').unlink()
    sweep.sigma.write(manifest_path, manifest)
    env = {**{k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}, **run_env}
    print(f'START GPU Water{beam}: {DEPTH} cm / {STEPS} steps', flush=True)
    with log.open('w') as f:
        subprocess.run(['stdbuf', '-oL', *cmd], cwd=folder, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    with log.open() as f:
        text = f.read()
    if f'Step {STEPS}, t = {DEPTH}/{DEPTH}' not in text or 'Solver completed.' not in text:
        raise RuntimeError(f'Incomplete GPU run: {folder}')
    (folder / 'complete').touch()
    print(f'DONE GPU Water{beam}', flush=True)
    return folder


def table(folder, name, axis):
    data = np.genfromtxt(folder / name, delimiter=',', names=True)
    return data, data[axis]


def report_case(beam, folder, refs):
    primary, xp = table(folder, 'dose_components_audit.csv', 'depth_cm')
    secondary, xs = table(folder, 'secondary_score_partition.csv', 'depth_cm')
    for xx in (xp, xs):
        np.testing.assert_allclose(xx - .01, X, atol=2e-11, rtol=0)
    gp = primary['primary_continuous']
    gt = gp + secondary['secondary_continuous']
    scores = []
    for ref in refs:
        data, xx = table(ref, 'dose.csv', 'depth_cm')
        np.testing.assert_allclose(xx.reshape(-1, 2).mean(1), X, atol=2e-12, rtol=0)
        scores.append(np.column_stack((data['beam_primary'], data['beam_primary']+data['chart'])))
    fp, ft = np.mean(scores, axis=0).reshape(-1, 2, 2).mean(1).T
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    fig.suptitle(f'Water {beam} MeV | {DEPTH} cm | paper T(E), no jump | 700 groups, 11×11 angles')
    rows = []
    for col, (component, g, f) in enumerate((('primary', gp, fp), ('total', gt, ft))):
        gpk, fpk = (int(np.argmax(a)) for a in (g, f))
        if not all(np.isfinite(a).all() and a[-1] < .8 * a[p] and p < len(a) - 25
                   for a, p in ((g, gpk), (f, fpk))):
            raise ValueError(f'No complete Bragg peak: Water{beam} {component}')
        gnorm = 100 * np.maximum(g, 0) / g[gpk]
        fnorm = 100 * np.maximum(f, 0) / f[fpk]
        delta = gnorm - fnorm
        absolute = g - f
        row = dict(beam_MeV=beam, score=component, depth_end_cm=DEPTH,
                   MAE_own_peak_normalized_pp=float(np.mean(abs(delta))),
                   RMSE_own_peak_normalized_pp=float(np.sqrt(np.mean(delta**2))),
                   MAE_MeV_cm=float(np.mean(abs(absolute))), RMSE_MeV_cm=float(np.sqrt(np.mean(absolute**2))),
                   raw_peak_bias_percent=float(100 * (g[gpk]/f[fpk]-1)),
                   GPU_peak_depth_cm=float(X[gpk]), FLUKA_peak_depth_cm=float(X[fpk]))
        rows.append(row)
        for ax, a, b, unit in ((axes[0,col], g, f, 'IDD (MeV/cm per incident proton)'),
                               (axes[1,col], gnorm, fnorm, '% of own peak')):
            ax.plot(X, a, label='GPU')
            ax.plot(X, b, '--', label='FLUKA')
            ax.set(xlabel='Depth (cm)', ylabel=unit, xlim=(0, DEPTH), title=component.capitalize())
            ax.grid(alpha=.2)
            ax.legend()
    np.savetxt(OUT / f'water{beam}_idd.csv', np.column_stack((X, gp, fp, gt, ft)), delimiter=',', comments='',
               header='depth_cm,GPU_primary,FLUKA_primary,GPU_total,FLUKA_total')
    fig.savefig(OUT / f'water{beam}_idd.pdf')
    print(json.dumps(rows, indent=2), flush=True)
    return fig, rows


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configure_fluka()
    manifests = {e: json.loads((sweep.OUT / 'gpu' / f'water{e if e == 280 else 320}' /
                                'run_manifest.json').read_text()) for e in BEAMS}
    rows = []
    with ThreadPoolExecutor(max_workers=4) as cpu, ThreadPoolExecutor(max_workers=1) as gpu:
        refs = {e: [cpu.submit(reference, e, seed) for seed in SEEDS[e]] for e in BEAMS}
        jobs = {e: gpu.submit(gpu_run, e, manifests[e]) for e in BEAMS}
        with PdfPages(OUT / 'water280_water330_extended_idd.pdf') as pdf:
            for e in BEAMS:
                fig, metrics = report_case(e, jobs[e].result(), [r.result() for r in refs[e]])
                pdf.savefig(fig)
                plt.close(fig)
                rows.extend(metrics)
                write_rows(OUT / 'extended_metrics.csv', rows)


if __name__ == '__main__':
    main()
