"""Compute Eq.(25) angular Cauchy errors and observed order for bone230."""

import csv
import json
import math
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from run_psi_order import BASE


ANGLES = (11, 21, 41)
LATERAL = 8
DX = 0.02
DE = 259.0 / 500


def load(angle, steps):
    folder = BASE / f'n{angle}_ny{LATERAL}_steps{steps}'
    if not json.loads((folder / 'status.json').read_text())['complete']:
        raise RuntimeError(f'Incomplete run: {folder}')
    values = np.loadtxt(folder / 'energy_moments.txt').reshape(steps, 500, 5)
    if not np.isfinite(values).all():
        raise RuntimeError(f'Nonfinite moment: {folder}')
    np.testing.assert_array_equal(values[:, :, 2], np.broadcast_to(np.arange(500), (steps, 500)))
    return values[:, 0, 1], values[:, :, 3:5]


def model_ratio(p):
    h11, h21, h41 = (2 / (n + 1) for n in ANGLES)
    if abs(p) < 1e-9:
        return math.log(h11 / h21) / math.log(h21 / h41)
    return (h11**p - h21**p) / (h21**p - h41**p)


def effective_order(ratio):
    if not math.isfinite(ratio) or ratio <= 0:
        return None
    low, high = -12.0, 12.0
    if (model_ratio(low) - ratio) * (model_ratio(high) - ratio) > 0:
        return None
    return float(brentq(lambda p: model_ratio(p) - ratio, low, high))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, choices=(500, 2000), default=2000)
    args = parser.parse_args()
    steps = args.steps
    curves = {n: load(n, steps) for n in ANGLES}
    x = curves[11][0]
    for n in ANGLES[1:]:
        np.testing.assert_array_equal(x, curves[n][0])
    psi = {n: values for n, (_, values) in curves.items()}
    cumulative = {}
    rows = []
    for component, label in enumerate(('psi1', 'psi2')):
        c11_21 = np.cumsum(np.sum(np.abs(psi[11][:, :, component] - psi[21][:, :, component]), axis=1)) * DX * DE
        c21_41 = np.cumsum(np.sum(np.abs(psi[21][:, :, component] - psi[41][:, :, component]), axis=1)) * DX * DE
        cumulative[label] = (c11_21, c21_41)
        for endpoint in (2.0, 6.0, 10.0, 20.0, 25.0, 40.0):
            if endpoint > steps * DX:
                continue
            index = round(endpoint / DX) - 1
            coarse, fine = float(c11_21[index]), float(c21_41[index])
            rows.append({'component': label, 'depth_end_cm': endpoint,
                         'error_11_21': coarse, 'error_21_41': fine,
                         'error_ratio': coarse / fine,
                         'observed_order': effective_order(coarse / fine)})
    with (BASE / f'eq25_angular_order_{steps}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data = np.column_stack((x, cumulative['psi1'][0], cumulative['psi1'][1],
                            cumulative['psi2'][0], cumulative['psi2'][1]))
    np.savetxt(BASE / f'eq25_cumulative_{steps}.csv', data, delimiter=',',
               header='depth_cm,psi1_error_11_21,psi1_error_21_41,psi2_error_11_21,psi2_error_21_41',
               comments='')
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout='constrained')
    for row, label in enumerate(('psi1', 'psi2')):
        ax, order_ax = axes[row]
        coarse, fine = cumulative[label]
        ax.plot(x, coarse, color='#c5521a', label='11 vs 21')
        ax.plot(x, fine, color='#007f86', label='21 vs 41')
        ax.set(ylabel=f'{label}: cumulative Eq. (25) difference')
        ax.legend()
        ax.grid(alpha=.25)
        valid = x >= 2.0 - 1e-10
        orders = [effective_order(a / b) if b > 0 else None
                  for a, b in zip(coarse[valid], fine[valid])]
        order_ax.plot(x[valid], [np.nan if p is None else p for p in orders], color='#007f86')
        order_ax.axhline(2.0, color='#444444', ls='--', label='Second order')
        order_ax.set(ylabel=f'{label}: observed order p')
        order_ax.grid(alpha=.25)
        order_ax.legend()
    for ax in axes[-1]:
        ax.set_xlabel('Integration depth limit (cm)')
    fig.suptitle('Bone 230 MeV: Eq. (25) adapted to angular refinement')
    fig.savefig(BASE / f'eq25_angular_order_{steps}.pdf')
    fig.savefig(BASE / f'eq25_angular_order_{steps}.png', dpi=170)
    plt.close(fig)
    (BASE / f'summary_{steps}.json').write_text(json.dumps({
        'formula': 'sum_{s,g}|integral_yzuv(psi_l^N)-integral_yzuv(psi_l^Nnext)|*Delta_x*Delta_E',
        'depth_step_cm': DX, 'energy_step_MeV': DE,
        'angular_spacings': {str(n): 2 / (n + 1) for n in ANGLES},
        'order_method': 'solve E11,21/E21,41 = (h11^p-h21^p)/(h21^p-h41^p)',
        'ideal_second_order_ratio': model_ratio(2), 'rows': rows,
    }, indent=2))
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
