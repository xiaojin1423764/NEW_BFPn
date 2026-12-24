#!/usr/bin/env python3
"""Bone230 sphere test: expand the 101 secondary UV chart to [-2, 2]^2."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'verification/figure9'))
from build_water230_joint_source import energy
from run_sigma101_material_cases import CALIBRATION, WORK, inputs, read, write_birth_table
from run_water230_full_fine_t import digest, write
from rerun_primary_loss_once import build
from run_sigma101_mirror import CASES
from run_sphere import remap
from run_local101_sphere import BASE, REL, RAW, calibrate

OUT = HERE / 'results/bone230-radial-wide-forward-source'
DOSE_BASE = HERE / 'results/bone230-radial-primary-local101-dose'
WIDTH = 4.0  # full chart width, so u,v are [-2,2]
ANGLE = 13


def make_table(out, angle, width):
    material = 'bone'
    ledgers = [WORK / 'fluka/calibration' / material / str(seed)
               for seed in CALIBRATION[material][1:]]
    for ledger in ledgers:
        meta = json.loads((ledger / 'manifest.json').read_text())
        for name, sha in meta['files'].items():
            if digest(ledger / name) != sha:
                raise ValueError(f'FLUKA calibration input changed: {ledger/name}')
    samples = [read(p) for p in ledgers]
    k, cut, ek, coverage, records = energy(np.concatenate([v[0] for v in samples]),
                                           sum(v[3][:, 1] for v in samples))
    archived = json.loads((HERE / 'results/sigma101-mirror-dual-20261217/inputs/bone/manifest.json').read_text())
    if len(records) != archived['source_proton_samples']:
        raise ValueError(f"Unexpected Bone230 calibration cohort: {len(records)}")
    table_meta = write_birth_table(out, angle, k, cut, ek, coverage, chart_width=width)
    path = out / f'joint_source_angle{angle}_chart{width:g}.bin'
    write(out / 'birth_manifest.json', dict(material=material, order=angle,
          u_range=[-width/2, width/2], v_range=[-width/2, width/2],
          source_proton_samples=len(records), **table_meta))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=OUT)
    ap.add_argument('--angle', type=int, choices=(11, 13, 21), default=ANGLE)
    ap.add_argument('--width', type=float, default=WIDTH, help='full u/v chart width')
    args = ap.parse_args()
    if args.angle < 3 or args.width <= 0:
        ap.error('--angle must be >=3 and --width must be positive')
    angle, width = args.angle, args.width
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    state = out / 'queue_status.json'
    try:
        table = make_table(out, angle, width)
        local_table = calibrate(RAW, out)
        prev_path = BASE / REL / 'run_manifest.json'
        prev = json.loads(prev_path.read_text())
        if prev['status'] != 'complete':
            raise ValueError('Local-dose baseline run is incomplete')
        binary = build(BASE, out)
        folder = out / REL
        folder.mkdir(parents=True, exist_ok=True)
        command = [str(binary), *prev['command'][1:]]
        command[command.index('--output-dir') + 1] = str(folder)
        command[command.index('--lu') + 1] = str(width)
        command[command.index('--lv') + 1] = str(width)
        command[command.index('--nmu') + 1] = str(angle)
        command[command.index('--nom') + 1] = str(angle)
        environment = dict(prev['environment'])
        environment.pop('BFPN_SPHERE_SOURCE_AWARE_LOSS', None)
        environment.pop('BFPN_SPHERE_PRIMARY_LOSS_ONCE', None)
        environment['BFPN_JOINT_BIRTH_SOURCE'] = str(table)
        environment['BFPN_SPHERE_PRIMARY_LOCAL101_FRACTION'] = str(local_table)
        manifest = dict(status='running', command=command, environment=environment,
          binary_sha256=digest(binary), source_table_sha256=digest(table), local_table_sha256=digest(local_table),
          previous_run=str(BASE / REL), uv_domain=[-width/2, width/2], angle_order=angle,
          changes=[f'widen joint 101 source chart and solver chart to [{-width/2:g},{width/2:g}]^2',
                   'preserve FLUKA-calibrated primary 101 local-deposition fraction',
                   'leave energy grid, material, stopping, sigma101, and spatial grid unchanged'])
        write(folder / 'run_manifest.json', manifest)
        write(state, dict(state='gpu', result=str(folder)))
        env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
        with (folder / 'run.log').open('w') as log:
            subprocess.run(command, env={**env, **environment}, stdout=log, stderr=subprocess.STDOUT, check=True)
        write(state, dict(state='remapping', result=str(folder)))
        (folder / 'local101_ab').mkdir(exist_ok=True)
        remap(folder / 'local101_ab', CASES['radial'][0], 2000, 2000,
              dy=8/15, plane_file=folder / 'sphere_dose_local101_planes.csv')
        x, total = np.loadtxt(folder / 'local101_ab/idd_total_output.txt').T
        base = np.genfromtxt(DOSE_BASE / REL / 'idd_local101.csv', delimiter=',', names=True)
        ref = base['FLUKA_total']
        np.testing.assert_allclose(x, base['AB_depth_cm'], atol=1e-9, rtol=0)
        mask = x <= 15
        metrics = dict(
          mae_0_15=float(np.mean(np.abs(total[mask]-ref[mask]))),
          rmse_0_15=float(np.sqrt(np.mean((total[mask]-ref[mask])**2))),
          integral_0_15_MeV_per_primary=float(total[mask].sum()*.02*1.757),
          total_integral_MeV_per_primary=float(total.sum()*.02*1.757),
          fluka_total_integral_MeV_per_primary=float(ref.sum()*.02*1.757),
          whole_mae=float(np.mean(np.abs(total-ref))),
          whole_rmse=float(np.sqrt(np.mean((total-ref)**2))),
          peak_bias_pct=float(100*(total.max()/ref.max()-1)),
          plateau_normalization='raw absolute dose; not peak normalized')
        ledger = np.genfromtxt(folder / 'joint_birth_ledger.csv', delimiter=',', names=True)
        metrics['source_chart_coverage_energy_fraction'] = float(ledger['transported_E'].sum()/ledger['all_E'].sum())
        metrics['source_energy_outside_chart_fraction'] = float(ledger['outside_chart_E'].sum()/ledger['all_E'].sum())
        metrics['source_energy_backward_fraction'] = float(ledger['backward_E'].sum()/ledger['all_E'].sum())
        np.savetxt(folder / 'idd_wide_source.csv', np.column_stack((x,total,ref,base['partial_total'])),
          delimiter=',', comments='', header='AB_depth_cm,GPU_wide_uv_total,FLUKA_total,previous_gpu_partial_total')
        if len(ledger) != 4000 or len(np.genfromtxt(folder / 'cn_energy_ledger.csv', delimiter=',', names=True)) != 8000:
            raise ValueError('Incomplete energy/source ledger')
        cn = np.genfromtxt(folder / 'cn_energy_ledger.csv', delimiter=',', names=True)['cn_residual']
        if not np.isfinite(cn).all() or np.max(np.abs(cn)) > 1e-8:
            raise ValueError(f'CN energy ledger does not close: max residual={np.max(np.abs(cn))}')
        write(folder / 'metrics.json', metrics)
        completed_manifest = json.loads((folder / 'run_manifest.json').read_text())
        completed_manifest.update(status='complete', returncode=0, metrics=str(folder / 'metrics.json'),
                                  ledger_max_abs_cn_residual=float(np.max(np.abs(cn))))
        write(folder / 'run_manifest.json', completed_manifest)
        write(state, dict(state='complete', result=str(folder), metrics=str(folder/'metrics.json')))
    except Exception as exc:
        write(state, dict(state='failed', error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
