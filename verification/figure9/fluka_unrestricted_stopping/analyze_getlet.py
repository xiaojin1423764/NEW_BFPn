"""Compare FLUKA's unrestricted PBONE stopping table with the bone230 model."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
FV = ROOT / 'independent_energy_reference/bone_230'
REFERENCE = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous/bone_230/idd_primary_output.txt'
FLUKA_TABLE = HERE / 'paper_bone_230_primary_stopping001_PBONE_GETLET.csv'
BASELINE_TABLE = ROOT / 'range_shift_diagnostic/log_stopping_controls/baseline.csv'
LOG_TABLE = ROOT / 'range_shift_diagnostic/log_stopping_controls/log_I_ZA_Tmax_delta.csv'
FLUKA_FV = FV / 'paper_bone_230_primary_stopping001_PBONE_GETLET/ng64000_dx0.01.csv'
BASELINE_FV = FV / 'ng64000_dx0.01.csv'

def r80(x, values):
    y = np.maximum(values, 0)
    y /= np.max(y)
    for i in range(int(np.argmax(y)), len(y) - 1):
        if y[i] >= .8 >= y[i + 1]:
            return float(x[i] + (.8 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    raise ValueError('No distal R80 crossing')

def fv_r80(path):
    d = np.genfromtxt(path, delimiter=',', names=True)
    return r80(d['depth_cm'], d['dose_eq112'] - d['catastrophic_loss'])

def main():
    f = np.genfromtxt(FLUKA_TABLE, delimiter=',', names=True)
    b = np.genfromtxt(BASELINE_TABLE, delimiter=',', names=True)
    l = np.genfromtxt(LOG_TABLE, delimiter=',', names=True)
    e, s = f['energy_MeV'], f['stopping_MeV_per_cm']
    assert len(f) == 1001 and e[0] == 1 and e[-1] == 260
    assert np.all(np.diff(e) > 0) and np.all(np.isfinite(s)) and np.all(s > 0)
    assert np.allclose(s, 17.57 * f['unrestricted_LET_keV_per_um_per_g_cm3'], rtol=1e-12)
    reference = np.loadtxt(REFERENCE)
    rr = r80(reference[:, 0], reference[:, 1])
    br = fv_r80(BASELINE_FV)
    fr = fv_r80(FLUKA_FV)
    reference_norm = np.maximum(reference[:, 1], 0)
    reference_norm /= reference_norm.max()
    errors = {}
    for name, path in [('original_s', BASELINE_FV), ('fluka_getlet_s', FLUKA_FV)]:
        curve = np.genfromtxt(path, delimiter=',', names=True)
        depths = curve['depth_cm']
        dose = np.maximum(curve['dose_eq112'] - curve['catastrophic_loss'], 0)
        dose /= dose.max()
        reference_on_depths = np.interp(depths, reference[:, 0], reference_norm)
        delta_pp = 100 * (dose - reference_on_depths)
        errors[name] = {}
        for region, mask in [
            ('plateau_0_6_cm', (depths > 0) & (depths < 6) & (reference_on_depths > .1)),
            ('full_0_25_cm', (depths > 0) & (depths <= 25)),
        ]:
            errors[name][region] = {
                'nodes': int(mask.sum()),
                'mae_pp': float(np.mean(np.abs(delta_pp[mask]))),
                'rmse_pp': float(np.sqrt(np.mean(delta_pp[mask] ** 2))),
            }
    bands = [(1, 10), (10, 30), (30, 50), (50, 100), (100, 150), (150, 230)]
    rows = []
    for low, high in bands:
        grid = np.linspace(low, high, 20001)
        csda = {}
        for key, d in [('fluka', f), ('solver', b), ('log_approx', l)]:
            stopping = np.interp(grid, d['energy_MeV'], d['stopping_MeV_per_cm'])
            csda[key] = float(np.trapezoid(1 / stopping, grid))
        rows.append({'low_MeV': low, 'high_MeV': high,
                     **{f'csda_{key}_cm': value for key, value in csda.items()},
                     'solver_minus_fluka_mm': 10 * (csda['solver'] - csda['fluka'])})
    with (HERE / 'csda_energy_bands.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        'fluka_version': '4-5.2',
        'fluka_package_sha256': '651324610be0c724a89f35efeacc91804d7a9b9064d61fe81c3f439677a773dc',
        'pBone_density_g_per_cm3': 1.757,
        'material_index': 28,
        'fluka_table_sha256': hashlib.sha256(FLUKA_TABLE.read_bytes()).hexdigest(),
        'fluka_idd_primary_r80_cm': rr,
        'fv_original_s_r80_cm': br,
        'fv_fluka_getlet_s_r80_cm': fr,
        'original_minus_fluka_idd_mm': 10 * (br - rr),
        'getlet_minus_fluka_idd_mm': 10 * (fr - rr),
        'r80_shortening_from_getlet_mm': 10 * (br - fr),
        'fraction_initial_r80_shift_removed': (br - fr) / (br - rr),
        'normalized_idd_errors': errors,
        'csda_bands': rows,
        'csda_1_230_solver_minus_fluka_mm': sum(row['solver_minus_fluka_mm'] for row in rows),
        'convention': 'Eq112 FV minus catastrophic-loss dose; fixed T, loss, and initial spectrum; each curve peak normalized.',
    }
    (HERE / 'summary.json').write_text(json.dumps(summary, indent=2))
    grid = np.linspace(1, 260, 1001)
    fluka_s = np.interp(grid, e, s)
    solver_s = np.interp(grid, b['energy_MeV'], b['stopping_MeV_per_cm'])
    baseline_dose = np.genfromtxt(BASELINE_FV, delimiter=',', names=True)
    getlet_dose = np.genfromtxt(FLUKA_FV, delimiter=',', names=True)
    def normalized(values):
        values = np.maximum(values, 0)
        return values / values.max()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    axes[0, 0].plot(grid, solver_s, label='Original S(E)', color='#d4551b')
    axes[0, 0].plot(grid, fluka_s, label='FLUKA GETLET', color='#007f86')
    axes[0, 0].set(xlim=(1, 260), yscale='log', xlabel='Proton energy (MeV)',
                   ylabel='Stopping power (MeV/cm)', title='A | PBONE unrestricted stopping')
    axes[0, 0].legend()
    axes[0, 1].plot(grid, 100 * (solver_s / fluka_s - 1), color='#6d47a5')
    axes[0, 1].axhline(0, color='#333333', lw=.8)
    axes[0, 1].set(xlim=(1, 260), xlabel='Proton energy (MeV)',
                   ylabel='Original minus FLUKA (%)', title='B | Stopping difference')
    for x, y, label, color, style in (
        (reference[:, 0], reference[:, 1], 'FLUKA primary IDD', '#252525', '--'),
        (baseline_dose['depth_cm'], baseline_dose['dose_eq112'] - baseline_dose['catastrophic_loss'],
         'FV original S(E)', '#d4551b', '-'),
        (getlet_dose['depth_cm'], getlet_dose['dose_eq112'] - getlet_dose['catastrophic_loss'],
         'FV FLUKA GETLET S(E)', '#007f86', '-'),
    ):
        axes[1, 0].plot(x, normalized(y), label=label, color=color, ls=style, lw=1.7)
    axes[1, 0].set(xlim=(19.5, 21.3), ylim=(0, 1.07), xlabel='Depth (cm)',
                   ylabel='Peak-normalized primary IDD', title='C | Distal range')
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].bar([f"{a}-{b}" for a, b in bands],
                   [row['solver_minus_fluka_mm'] for row in rows], color='#527f9c')
    axes[1, 1].set(xlabel='Energy band (MeV)', ylabel='Original minus FLUKA CSDA (mm)',
                   title='D | Contribution by energy band')
    axes[1, 1].tick_params(axis='x', rotation=35)
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle('Bone 230 MeV | FLUKA stopping and range isolation', fontsize=15)
    fig.savefig(HERE / 'fluka_getlet_range_diagnostic.pdf')
    fig.savefig(HERE / 'fluka_getlet_range_diagnostic.png', dpi=180)
    plt.close(fig)
    curves = [
        (reference[:, 0], reference[:, 1], 'FLUKA primary IDD', '#252525', '--', rr),
        (baseline_dose['depth_cm'], baseline_dose['dose_eq112'] - baseline_dose['catastrophic_loss'],
         'FV: original S(E)', '#d4551b', '-', br),
        (getlet_dose['depth_cm'], getlet_dose['dose_eq112'] - getlet_dose['catastrophic_loss'],
         'FV: FLUKA GETLET S(E)', '#007f86', '-', fr),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout='constrained',
                             gridspec_kw={'height_ratios': [1.4, 1]})
    for x, y, label, color, style, range80 in curves:
        for ax in axes:
            ax.plot(x, normalized(y), label=f'{label}  (R80 {range80:.3f} cm)',
                    color=color, ls=style, lw=1.9)
    axes[0].set(xlim=(0, 25), ylim=(-.02, 1.06), title='Full primary IDD, 0–25 cm',
                ylabel='Peak-normalized dose')
    axes[1].set(xlim=(19, 22), ylim=(-.02, 1.06), title='Bragg peak and distal falloff',
                xlabel='Depth in PBONE (cm)', ylabel='Peak-normalized dose')
    for ax in axes:
        ax.grid(alpha=.23)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(loc='upper left', fontsize=9)
    fig.suptitle('Bone 230 MeV | Effect of FLUKA stopping power on primary IDD', fontsize=15)
    fig.savefig(HERE / 'full_primary_idd_fluka_stopping.pdf')
    fig.savefig(HERE / 'full_primary_idd_fluka_stopping.png', dpi=180)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k != 'csda_bands'}, indent=2))

if __name__ == '__main__':
    main()
