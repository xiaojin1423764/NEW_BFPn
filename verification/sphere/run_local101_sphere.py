#!/usr/bin/env python3
"""Bone230 sphere control: use measured local 101 energy only in primary dose."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from rerun_primary_loss_once import build, digest, write
from run_sigma101_mirror import CASES
from run_sphere import HERE, remap

RESULTS = HERE / 'results'
BASE = RESULTS / 'sigma101-mirror-dual-20261223-source-aware'
RAW = RESULTS / 'bone230-radial-matched-birth-audit' / 'local'
REL = Path('bone230/gpu/radial/C/radial')
OUTPUT = RESULTS / 'bone230-radial-primary-local101-dose'
FLAG = 'BFPN_SPHERE_PRIMARY_LOCAL101_FRACTION'
PLANE = 'sphere_dose_local101_planes.csv'


def rows(path):
    with path.open(newline='') as f:
        reader = csv.reader(f)
        next(reader)
        yield from reader


def key(row):
    # Both FLUKA records use identical precision; position is in FLUKA cm.
    return (int(row[0]), *(float(v) for v in row[1:4]))


def calibrate(raw, out):
    collisions = raw / 'local001_COLLISIONS.csv'
    records = raw / 'local001_LOCAL.csv'
    events = {}
    for row in rows(collisions):
        ident = key(row)
        energy, weight = map(float, row[4:6])
        if ident in events or not (1 <= energy < 260 and weight > 0):
            raise ValueError(f'Invalid or duplicate 101 event: {row}')
        events[ident] = energy, weight
    local = defaultdict(float)
    for row in rows(records):
        ident = key(row)
        if ident in events:
            # Column 8 already includes the track weight. Include all species.
            local[ident] += float(row[7])
    values = np.array([(e, w, local.get(k, 0.0)) for k, (e, w) in events.items()])
    if len(values) == 0 or not np.isfinite(values).all() or not local:
        raise ValueError('Could not match FLUKA collision and local dose records')
    # Keep bins of nominal width 10 MeV, merging sparse edge bins. Events
    # without a corresponding deposition are retained with zero local energy.
    bands, pending = [], []
    for idx in range(26):
        pending.extend(np.flatnonzero((values[:, 0] >= 10 * idx) & (values[:, 0] < 10 * (idx + 1))))
        if len(pending) >= 40:
            bands.append(pending)
            pending = []
    if pending and bands:
        bands[-1].extend(pending)
    if len(bands) < 2:
        raise ValueError('Insufficient independent energy bands for local calibration')
    bins = []
    for band in bands:
        e, w, q = values[band].T
        bins.append((e.min(), e.max(), len(band), np.dot(e, w) / w.sum(), q.sum() / w.sum(), q.sum() / np.dot(e, w)))
    bins = np.asarray(bins)
    if len(bins) < 2 or not ((bins[:, 5] >= 0) & (bins[:, 5] <= 1)).all():
        raise ValueError('Invalid local energy fractions')
    g = 1 + (np.arange(500) + .5) * .518
    fraction = np.interp(g, bins[:, 3], bins[:, 5])
    table = out / 'primary_101_local_dose_fraction.txt'
    np.savetxt(table, fraction, fmt='%.17g')
    np.savetxt(out / 'calibration_bins.csv', bins, delimiter=',', comments='',
               header='sample_min_MeV,sample_max_MeV,events,weighted_mean_E_MeV,mean_local_MeV,fraction')
    write(out / 'calibration.json', dict(collisions=len(events), collisions_with_local=len(local),
          local_MeV_per_primary=values[:, 2].sum() / 50000, input_sha256={str(p): digest(p) for p in (collisions, records)},
          table_sha256=digest(table), interpolation='linear between bin means; constant outside their range'))
    return table


def compare(folder):
    geom = CASES['radial'][0]
    scored = folder / 'local101_ab'
    scored.mkdir(exist_ok=True)
    remap(scored, geom, 2000, 2000, dy=8/15, plane_file=folder / PLANE)
    x, p = np.loadtxt(scored / 'idd_output.txt').T
    _, t = np.loadtxt(scored / 'idd_total_output.txt').T
    old = np.genfromtxt(BASE / REL / 'idd_source_aware.csv', delimiter=',', names=True)
    np.testing.assert_allclose(x, old['AB_depth_cm'], atol=1e-9, rtol=0)
    np.testing.assert_allclose(p, old['baseline_primary'], atol=1e-7, rtol=1e-7)
    # Isolate the new local term with the same AB remapping.
    raw = np.loadtxt(folder / PLANE, delimiter=',', skiprows=1)
    local_dir = folder / 'local_component'
    local_dir.mkdir(exist_ok=True)
    local_planes = local_dir / 'planes.csv'
    np.savetxt(local_planes, raw[:, [0, 1, 2, 5, 5]], delimiter=',', comments='',
               header='s_cm,y_cm,z_cm,primary_area_dose,total_area_dose')
    remap(local_dir, geom, 2000, 2000, dy=8/15, plane_file=local_planes)
    local_x, local = np.loadtxt(local_dir / 'idd_output.txt').T
    np.testing.assert_allclose(x, local_x, atol=1e-9, rtol=0)
    secondary = t - p - local
    np.testing.assert_allclose(secondary, old['total_source_aware'] - old['primary_energy_accounting'], atol=1e-7, rtol=1e-7)
    ref = old['FLUKA_DOSE']
    def metrics(v):
        return dict(integral_MeV_per_primary=.02 * 1.757 * v.sum(), mae=np.abs(v-ref).mean(),
                    rmse=np.sqrt(np.mean((v-ref)**2)), peak_bias_pct=(v.max()/ref.max()-1)*100)
    write(folder / 'metrics.json', dict(previous=metrics(old['total_source_aware']), local_and_transported=metrics(t),
          measured_local_on_gpu_MeV_per_primary=.02*1.757*local.sum(), fluka_total_MeV_per_primary=.02*1.757*ref.sum(),
          modelled_secondary_MeV_per_primary=.02*1.757*secondary.sum(), omitted='nonlocal deposition of untransported products'))
    np.savetxt(folder / 'idd_local101.csv', np.column_stack((x, p, local, secondary, t, old['total_source_aware'], ref)),
               delimiter=',', comments='', header='AB_depth_cm,primary_continuous,local101,secondary_transported,partial_total,prior_total,FLUKA_total')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=OUTPUT)
    ap.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        calibrate(RAW, out)
        return
    state = out / 'queue_status.json'
    try:
        write(state, dict(state='building'))
        table = calibrate(RAW, out)
        previous = json.loads((BASE / REL / 'run_manifest.json').read_text())
        if previous['status'] != 'complete' or digest(Path(previous['command'][0])) != previous['binary_sha256']:
            raise ValueError('Archived run binary failed verification')
        for path, sha in previous['inputs_sha256'].items():
            if digest(Path(path)) != sha:
                raise ValueError(f'Archived run input changed: {path}')
        binary = build(BASE, out)
        folder = out / REL
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [str(binary), *previous['command'][1:]]
        cmd[cmd.index('--output-dir')+1] = str(folder)
        environment = {k: v for k, v in previous['environment'].items()
                       if k not in ('BFPN_SPHERE_SOURCE_AWARE_LOSS', 'BFPN_SPHERE_PRIMARY_LOSS_ONCE')}
        environment[FLAG] = str(table)
        env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
        write(folder / 'run_manifest.json', dict(status='running', command=cmd, environment=environment,
              binary_sha256=digest(binary), calibration_sha256=digest(table),
              dose='primary continuous + measured 101 collision-local + transported secondary only'))
        write(state, dict(state='gpu', result=str(folder)))
        with (folder / 'run.log').open('w') as log:
            subprocess.run(cmd, env={**env, **environment}, stdout=log, stderr=subprocess.STDOUT, check=True)
        write(state, dict(state='verifying', result=str(folder)))
        compare(folder)
        manifest = json.loads((folder / 'run_manifest.json').read_text())
        write(folder / 'run_manifest.json', {**manifest, 'status': 'complete'})
        write(state, dict(state='complete', result=str(folder), metrics=str(folder / 'metrics.json')))
    except Exception as exc:
        write(state, dict(state='failed', error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
