"""Audit water stopping and isolate its primary range effect in the FV model."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLE = HERE / 'paper_water_230_stopping001_PWATER_GETLET.csv'
REFERENCE = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous'


def stopping(e):
    beta2 = e * (e + 2 * 938.3) / (e + 938.3)**2
    return sum(mass * .307 * (z / a) / beta2 *
               (np.log(2 * .51099895e6 * beta2 / (1 - beta2) / excitation) - beta2)
               for z, a, mass, excitation in ((1, 1, .1111, 19), (8, 16, .8889, 104.8)))


def normalized(y):
    y = np.maximum(y, 0)
    return y / y.max()


def r80(x, y):
    y = normalized(y)
    for i in range(int(np.argmax(y)), len(y) - 1):
        if y[i] >= .8 >= y[i + 1] and y[i] != y[i + 1]:
            return float(x[i] + (.8 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    raise ValueError('No distal R80')


def main():
    table = np.genfromtxt(TABLE, delimiter=',', names=True)
    e, s = table['energy_MeV'], table['stopping_MeV_per_cm']
    assert len(e) == 10001 and e[0] == 1 and e[-1] == 260
    assert np.isfinite(s).all() and (s > 0).all() and (np.diff(e) > 0).all()
    np.testing.assert_allclose(s, 10 * table['unrestricted_LET_keV_per_um_per_g_cm3'], rtol=1e-11)
    with (ROOT / 'eq112_113_weak_reference_secondary/angle11_vs21_measured_errors.csv').open() as f:
        archived_errors = list(csv.DictReader(f))
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    axes[0, 0].plot(e, stopping(e), label='Original S(E)', color='#d4551b')
    axes[0, 0].plot(e, s, label='FLUKA PWATER GETLET', color='#007f86')
    axes[0, 0].set(yscale='log', xlabel='Energy (MeV)', ylabel='Stopping (MeV/cm)')
    axes[0, 0].legend()
    axes[0, 1].plot(e, 100 * (stopping(e) / s - 1))
    axes[0, 1].set(xlabel='Energy (MeV)', ylabel='Original minus FLUKA (%)')
    for col, energy in enumerate((100, 230)):
        fv = ROOT / 'independent_energy_reference'
        if energy == 100:
            fv /= 'water_100'
        ref = np.loadtxt(REFERENCE / f'water_{energy}/idd_primary_output.txt')
        reference_r80 = r80(ref[:, 0], ref[:, 1])
        ranges = {}
        ax = axes[1, col]
        ax.plot(ref[:, 0], normalized(ref[:, 1]), '--', color='black', label='FLUKA primary IDD')
        for label, path, color in (
            ('original', fv / 'ng64000_dx0.005.csv', '#d4551b'),
            ('getlet', fv / TABLE.stem / 'ng64000_dx0.005.csv', '#007f86'),
        ):
            d = np.genfromtxt(path, delimiter=',', names=True)
            y = d['dose_eq112'] - d['catastrophic_loss']
            assert np.isfinite(y).all()
            ranges[label] = r80(d['depth_cm'], y)
            ax.plot(d['depth_cm'], normalized(y), color=color, label=f'FV {label} S(E)')
        grid = np.linspace(1, energy, 100001)
        row = {
            'energy_MeV': energy,
            'stopping_original_MeV_per_cm': float(stopping(energy)),
            'stopping_fluka_MeV_per_cm': float(np.interp(energy, e, s)),
            'csda_original_minus_fluka_mm': float(10 * np.trapezoid(
                1 / stopping(grid) - 1 / np.interp(grid, e, s), grid)),
            'fluka_primary_r80_cm': reference_r80,
            'fv_original_r80_cm': ranges['original'],
            'fv_getlet_r80_cm': ranges['getlet'],
            'fv_original_minus_fluka_mm': 10 * (ranges['original'] - reference_r80),
            'fv_getlet_minus_fluka_mm': 10 * (ranges['getlet'] - reference_r80),
            'fv_range_increase_from_S_only_mm': 10 * (ranges['getlet'] - ranges['original']),
        }
        folder = ROOT / f'eq112_113_weak_reference_secondary/uv_four_case_angle21/water{energy}'
        d = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
        row['displayed_primary_21x21_minus_fluka_mm'] = 10 * (r80(d['depth_cm'], d['primary_continuous']) - reference_r80)
        row['archived_total_21x21_minus_fluka_mm'] = float(next(
            item['delta_r80_mm'] for item in archived_errors
            if item['case'] == f'water{energy}' and item['angular_grid'] == '21x21' and item['component'] == 'total'))
        rows.append(row)
        ax.set(xlim=(7, 8.1) if energy == 100 else (31.5, 33.3), ylim=(-.02, 1.06),
               title=f'Water {energy} MeV: energy-only S replacement',
               xlabel='Depth (cm)', ylabel='Peak-normalized primary IDD')
        ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.22)
    fig.suptitle('Water stopping audit: fixed T(E), loss and incident spectrum')
    fig.savefig(HERE / 'water_stopping_diagnostic.pdf')
    fig.savefig(HERE / 'water_stopping_diagnostic.png', dpi=170)
    plt.close(fig)
    summary = {
        'fluka_version': '4-5.2', 'material_index': 26, 'material': 'PWATER',
        'density_g_cm3': 1., 'fluka_log_excitation_eV': 75.485,
        'solver_effective_excitation_eV': float(np.exp((.1111 * np.log(19) + .8889 * .5 * np.log(104.8)) / (.1111 + .8889 * .5))),
        'table_sha256': hashlib.sha256(TABLE.read_bytes()).hexdigest(),
        'rows': rows,
        'scope': 'S-only primary energy FV diagnostic, not a rerun of the full angular transport or secondary dose. No curve depth shifts applied.',
    }
    (HERE / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (HERE / 'range_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
