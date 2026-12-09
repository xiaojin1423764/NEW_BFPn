"""Compare psi1/psi2 angular-grid changes without dose scoring."""

import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_psi_angle_probe import OUT


def load(angle):
    folder = OUT / f'angle{angle}'
    status = json.loads((folder / 'status.json').read_text())
    if not status['complete']:
        raise RuntimeError(f'Incomplete run: {folder}')
    raw = np.loadtxt(folder / 'energy_moments.txt').reshape(500, 500, 5)
    if not np.isfinite(raw).all():
        raise RuntimeError(f'Nonfinite moments: {folder}')
    return raw[:, 0, 1], raw[:, :, 3:5]


def main():
    curves = {angle: load(angle) for angle in (5, 11, 21)}
    depth = curves[21][0]
    for angle in (5, 11):
        np.testing.assert_array_equal(depth, curves[angle][0])
    psi = {angle: values for angle, (_, values) in curves.items()}
    difference = {(5, 11): np.abs(psi[5] - psi[11]),
                  (11, 21): np.abs(psi[11] - psi[21])}
    labels = ('psi1', 'psi2')
    rows, fractions = [], {}
    for component, label in enumerate(labels):
        scale = np.sum(np.abs(psi[21][:, :, component]))
        d_5_11 = np.sum(difference[5, 11][:, :, component])
        d_11_21 = np.sum(difference[11, 21][:, :, component])
        per_depth_5_11 = np.sum(difference[5, 11][:, :, component], axis=1)
        per_depth_11_21 = np.sum(difference[11, 21][:, :, component], axis=1)
        fractions[label] = float(np.mean(per_depth_11_21 < per_depth_5_11))
        for index in (99, 299, 499):
            a = np.sum(difference[5, 11][index, :, component])
            b = np.sum(difference[11, 21][index, :, component])
            ref = np.sum(np.abs(psi[21][index, :, component]))
            rows.append({'component': label, 'scope': f'x={depth[index]:g} cm',
                         'd5_11_over_21': a / ref, 'd11_21_over_21': b / ref,
                         'successive_difference_ratio': b / a if a else float('nan')})
        rows.append({'component': label, 'scope': '0-10 cm all energy groups',
                     'd5_11_over_21': d_5_11 / scale,
                     'd11_21_over_21': d_11_21 / scale,
                     'successive_difference_ratio': d_11_21 / d_5_11})
    with (OUT / 'psi_angular_change.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / 'summary.json').write_text(json.dumps({
        'comparison': 'Cauchy differences between integrated DG coefficients, not error against FLUKA or a continuum solution',
        'quantity': 'energy_moments.txt psi1_integral and psi2_integral; primary plus secondary, integrated over y,z,u,v with solver weight',
        'runs': [5, 11, 21],
        'fraction_depths_with_smaller_11_to_21_change': fractions,
        'rows': rows}, indent=2))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, layout='constrained')
    for component, label in enumerate(labels):
        ax = axes[component]
        for pair, color in (((5, 11), '#c5521a'), ((11, 21), '#007f86')):
            values = (np.sum(difference[pair][:, :, component], axis=1)
                      / np.maximum(np.sum(np.abs(psi[21][:, :, component]), axis=1), 1e-30))
            ax.plot(depth, values, label=f'{pair[0]} vs {pair[1]}', color=color)
        ax.set(ylabel=f'{label}: relative L1 change', yscale='log')
        ax.grid(alpha=.25)
        ax.legend()
    axes[-1].set_xlabel('Depth (cm)')
    fig.suptitle('Bone 230 MeV, FLUKA S(E): angular changes in integrated psi coefficients')
    fig.savefig(OUT / 'psi_angular_change.pdf')
    fig.savefig(OUT / 'psi_angular_change.png', dpi=170)
    plt.close(fig)
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
