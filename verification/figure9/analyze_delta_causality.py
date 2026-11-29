"""Compare water230 angle-grid effects in full and controlled diagnostic runs."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'delta_causality'
FLUKA = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230'
FULL = ROOT / 'eq112_113_weak_reference_secondary'


def normalized(values):
    positive = np.maximum(values, 0)
    return positive / positive.max()


def crossing(x, y, level):
    peak = int(y.argmax())
    for i in range(peak - 1, -1, -1):
        if y[i] <= level <= y[i+1]:
            return x[i] + (level-y[i]) * (x[i+1]-x[i]) / (y[i+1]-y[i])
    raise RuntimeError(f'No proximal {level} crossing')


def read_run(folder, mode):
    data = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
    x = data['depth_cm']
    raw = data['primary_continuous'] if mode == 'primary' else (
        data['primary_material'] + data['secondary_material'])
    return x, raw, normalized(raw)


def score(x, raw, y, mode):
    ref = np.loadtxt(FLUKA / ('idd_primary_output.txt' if mode == 'primary'
                               else 'idd_secondary_difference.txt'))
    fx = ref[:, 0]
    fy = normalized(ref[:, 1 if mode == 'primary' else 3])
    ref_on_x = np.interp(x, fx, fy)
    p50 = crossing(fx, fy, 0.5)
    plateau = (x > 0) & (x < min(6.0, p50)) & (ref_on_x > 0.1)
    difference_pp = 100.0 * (y[plateau] - ref_on_x[plateau])
    return {
        'raw_peak': float(raw.max()),
        'peak_depth_cm': float(x[raw.argmax()]),
        'plateau_mae_pp': float(np.mean(np.abs(difference_pp))),
        'plateau_rmse_pp': float(np.sqrt(np.mean(difference_pp**2))),
        'plateau_signed_mean_pp': float(np.mean(difference_pp)),
        'plateau_count': int(plateau.sum()),
    }


rows = []
for variant in ('full', 'integrated', 'no_angle', 'smooth01', 'smooth'):
    for mode in ('primary', 'total'):
        curves = {}
        for angle in (11, 21):
            folder = (FULL / ('uv_four_case' if angle == 11 else
                              'uv_four_case_angle21') / 'water230') if variant == 'full' else (
                OUT / f'{variant}_n{angle}_lu2')
            status = folder / 'status.json'
            if not (folder / 'dose_components_audit.csv').exists() or (
                variant != 'full' and (
                    not status.exists() or not json.loads(status.read_text()).get('complete')
                )
            ):
                print(f'Missing {folder}; skipping {variant}', flush=True)
                break
            x, raw, y = read_run(folder, mode)
            row = {'variant': variant, 'mode': mode, 'angle': angle}
            row.update(score(x, raw, y, mode))
            rows.append(row)
            curves[angle] = (x, raw, y)
        if len(curves) == 2:
            x11, raw11, y11 = curves[11]
            x21, raw21, y21 = curves[21]
            assert np.array_equal(x11, x21)
            comparison = {
                'variant': variant, 'mode': mode,
                'raw_peak_ratio_21_to_11': float(raw21.max() / raw11.max()),
                'raw_5cm_ratio_21_to_11': float(raw21[np.argmin(abs(x11-5.0))] /
                                                 raw11[np.argmin(abs(x11-5.0))]),
                'normalized_max_grid_gap_pp': float(100 * np.max(np.abs(y21-y11))),
                'normalized_plateau_mean_grid_gap_pp': float(100 * np.mean(y21[x11 < 6]-y11[x11 < 6])),
            }
            print(json.dumps(comparison, sort_keys=True))

if rows:
    with (OUT / 'water230_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {OUT / "water230_metrics.csv"}')
