#!/usr/bin/env python3
"""Compare both fresh water fits on common energies and on the shared GPU grid."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / 'results/water-fresh-sigma101-330-250-20261230'
GPU = 'primary_sigma101_gpu500_Emax260_cm_inverse.txt'


def read_fits(root):
    result = {}
    for cap in (330, 250):
        folder = root / f'cap{cap}' / 'input'
        manifest = json.loads((folder/'sigma101_manifest.json').read_text())
        if manifest['cap_MeV'] != cap or manifest['calibration_bins'] != 1000:
            raise ValueError(f'Unexpected fit configuration: {folder}')
        pooled = np.genfromtxt(folder/'sigma101_fit_bins.csv', delimiter=',', names=True)
        midpoint = (pooled['E_low_MeV'] + pooled['E_high_MeV']) / 2
        rate = pooled['sigma101_cm_inverse']
        gpu = np.loadtxt(folder/GPU)
        if gpu.shape != (500,) or not all(np.isfinite(x).all() for x in (rate, gpu)):
            raise ValueError(f'Invalid cross section table: {folder}')
        result[cap] = (midpoint, rate, gpu)
    return result


def stats(energy, a, b):
    delta = a - b
    positive = b > 0
    rel = 100 * delta[positive] / b[positive]
    index = np.argmax(abs(delta))
    return dict(n=len(energy), first_center_MeV=float(energy[0]), last_center_MeV=float(energy[-1]),
                MAE_cm_inverse=float(np.mean(abs(delta))), RMSE_cm_inverse=float(np.sqrt(np.mean(delta**2))),
                max_abs_cm_inverse=float(abs(delta[index])), max_abs_at_MeV=float(energy[index]),
                mean_signed_cm_inverse=float(np.mean(delta)), n_relative=len(rel),
                relative_MAE_percent=float(np.mean(abs(rel))) if len(rel) else None,
                relative_RMSE_percent=float(np.sqrt(np.mean(rel**2))) if len(rel) else None,
                relative_max_abs_percent=float(np.max(abs(rel))) if len(rel) else None)


def compare(root):
    fit = read_fits(root)
    e330, y330, gpu330 = fit[330]
    e250, y250, gpu250 = fit[250]
    full_low, full_high = 0., 250.
    low, high = max(e330[0], e250[0]), min(e330[-1], e250[-1])
    ef = (np.arange(1000) + .5) * .25
    back = np.linspace(1., 260., 501)
    eg = (back[:-1] + back[1:]) / 2
    methods = {
        'fitted_curve': (ef, np.interp(ef, e330, y330), np.interp(ef, e250, y250), ef-.125, ef+.125),
        'GPU_500_group': (eg, gpu330, gpu250, back[:-1], back[1:]),
    }
    ranges = {'nominal_overlap': (full_low, full_high), 'between_shared_fit_centers': (low, high),
              '20_to_230_MeV': (20., 230.)}
    summary = {}
    for name, (energy, a, b, left, right) in methods.items():
        summary[name] = {}
        for label, (emin, emax) in ranges.items():
            mask = (energy >= emin) & (energy <= emax) if name == 'fitted_curve' else (left >= emin) & (right <= emax)
            summary[name][label] = stats(energy[mask], a[mask], b[mask])
    out = root / 'sigma101_comparison'
    out.mkdir(exist_ok=True)
    tmp = out / 'metrics.tmp'
    with (out/'pointwise.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['method','E_MeV','E_low_MeV','E_high_MeV','sigma330_cm_inverse','sigma250_cm_inverse','delta_cm_inverse','delta_over_sigma250_percent'])
        for name, (energy, a, b, left, right) in methods.items():
            use = (left >= full_low) & (right <= full_high)
            for e, l, r, s330, s250 in zip(energy[use], left[use], right[use], a[use], b[use]):
                writer.writerow([name,e,l,r,s330,s250,s330-s250,100*(s330-s250)/s250 if s250>0 else ''])
    report = dict(reference_for_relative_error='0–250 MeV fit', fitted_comparison_grid='0.25 MeV centers; linear interpolation of both pooled fit curves',
                  GPU_comparison_grid='500 identical groups on 1–260 MeV; require the whole group within each stated window',
                  between_shared_fit_centers_MeV=[low,high], metrics=summary)
    tmp.write_text(json.dumps(report, indent=2)+'\n')
    tmp.replace(out/'metrics.json')
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait', action='store_true')
    args = p.parse_args()
    files = [ROOT/f'cap{cap}'/'input/sigma101_manifest.json' for cap in (330,250)]
    (ROOT / 'sigma101_comparison').mkdir(exist_ok=True)
    if args.wait:
        print('Waiting for both 1000-bin calibration manifests.', flush=True)
        while not all(f.is_file() for f in files):
            pid = int((ROOT/'queue.pid').read_text())
            proc = Path(f'/proc/{pid}/cmdline')
            try:
                alive = b'run_fresh_water_sigma101_queue.py' in proc.read_bytes()
            except FileNotFoundError:
                alive = False
            if not alive and not all(f.is_file() for f in files):
                raise SystemExit('Main queue stopped before both fits were available.')
            time.sleep(15)
    compare(ROOT)


if __name__ == '__main__':
    main()
