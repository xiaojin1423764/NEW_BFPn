"""Compare complete centered-FD bone230 runs with and without FLUKA S(E)."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from run_sine_galerkin_bone230 import BASE, REF, normalized, score

PARENT = BASE / 'centered_fd_bone230'
OUT = PARENT / 'fluka_stopping'

def crossing(x, y, level):
    for i in range(int(np.argmax(y)), len(y) - 1):
        if y[i] >= level >= y[i + 1] and y[i] != y[i + 1]:
            return float(x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    raise ValueError(f'No distal {level=} crossing')

def load(folder):
    status = json.loads((folder / 'status.json').read_text())
    if not status['complete']:
        raise ValueError(f'Run incomplete: {folder}')
    d = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
    assert len(d) == 2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    recorded = json.loads((folder / 'metrics.json').read_text())
    actual = score(folder)
    for mode in ('primary', 'total'):
        for key in recorded[mode]:
            np.testing.assert_allclose(recorded[mode][key], actual[mode][key], rtol=1e-12, atol=1e-12)
    total = d['primary_material'] + d['secondary_material']
    np.testing.assert_allclose(total, np.loadtxt(folder / 'idd_total_output.txt')[:, 1], rtol=0, atol=1e-10)
    return {'depth': d['depth_cm'], 'primary': normalized(d['primary_continuous']),
            'total': normalized(total), 'metrics': actual}

def metrics(curve, fx, fy, component):
    x, y = curve['depth'], curve[component]
    difference = 100 * (y - np.interp(x, fx, fy))
    result = {'r80_cm': crossing(x, y, .8),
              'delta_fluka_r80_mm': 10 * (crossing(x, y, .8) - crossing(fx, fy, .8)),
              'w80_20_mm': 10 * (crossing(x, y, .2) - crossing(x, y, .8)),
              'peak_depth_cm': float(x[np.argmax(y)]),
              'plateau_nodes': curve['metrics'][component]['plateau_nodes'],
              'plateau_mae_pp': curve['metrics'][component]['plateau_mae_pp'],
              'plateau_rmse_pp': curve['metrics'][component]['plateau_rmse_pp']}
    for end in (25, 40):
        m = (x > 0) & (x <= end)
        result[f'full_0_{end}_nodes'] = int(m.sum())
        result[f'full_0_{end}_mae_pp'] = float(np.mean(np.abs(difference[m])))
        result[f'full_0_{end}_rmse_pp'] = float(np.sqrt(np.mean(difference[m] ** 2)))
    return result

def main(angles):
    references = {}
    for component, filename, col in [('primary', 'idd_primary_output.txt', 1),
                                      ('total', 'idd_secondary_difference.txt', 3)]:
        ref = np.loadtxt(REF / filename)
        references[component] = ref[:, 0], normalized(ref[:, col])
    all_rows = []
    new_curves = {}
    with PdfPages(OUT / 'idd_fluka_stopping_comparison.pdf') as pdf:
        for angle in angles:
            runs = {'original': load(PARENT / f'angle{angle}/full'),
                    'fluka_S': load(OUT / f'angle{angle}/full')}
            new_curves[angle] = runs['fluka_S']
            np.testing.assert_array_equal(runs['original']['depth'], runs['fluka_S']['depth'])
            depths = runs['original']['depth']
            curve_columns = [depths]
            curve_headers = ['depth_cm']
            for component in ('primary', 'total'):
                fx, fy = references[component]
                curve_columns.append(np.interp(depths, fx, fy))
                curve_headers.append(f'fluka_{component}_normalized')
                for variant, curve in runs.items():
                    curve_columns.append(curve[component])
                    curve_headers.append(f'{variant}_{component}_normalized')
            np.savetxt(OUT / f'idd_angle{angle}_normalized.csv', np.column_stack(curve_columns),
                       delimiter=',', header=','.join(curve_headers), comments='')
            fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), layout='constrained')
            fig.suptitle(f'Bone 230 MeV | Full transport | {angle} x {angle} centered FD + DST-I', fontsize=15)
            for col, component in enumerate(('primary', 'total')):
                fx, fy = references[component]
                rows = {}
                for variant, curve in runs.items():
                    values = metrics(curve, fx, fy, component)
                    row = {'angle': angle, 'variant': variant, 'component': component, **values}
                    rows[variant] = row
                    all_rows.append(row)
                for row in range(2):
                    ax = axes[row, col]
                    ax.plot(fx, fy, color='#222222', ls='--', lw=1.6, label='FLUKA reference')
                    for variant, label, color in [('original', 'Original S(E)', '#d4551b'),
                                                   ('fluka_S', 'FLUKA S(E), primary + secondary', '#007f86')]:
                        curve = runs[variant]
                        ax.plot(curve['depth'], curve[component], color=color, lw=1.7, label=label)
                    ax.set(xlim=(0, 40) if row == 0 else (19, 22), ylim=(-.02, 1.06),
                           xlabel='Depth (cm)', ylabel='Peak-normalized IDD',
                           title=(('Primary: continuous score' if component == 'primary'
                                   else 'Total: primary + secondary material scores')
                                  if row == 0 else 'Bragg peak and distal falloff'))
                    ax.grid(alpha=.23)
                    ax.spines[['top', 'right']].set_visible(False)
                    ax.legend(fontsize=8, loc='upper right' if row == 0 else 'lower left')
                    if row == 0:
                        note = 'Plateau MAE / RMSE (pp)\n'
                        note += '\n'.join(f"{label}: {rows[key]['plateau_mae_pp']:.3f} / {rows[key]['plateau_rmse_pp']:.3f}"
                                          for key, label in [('original', 'Original'), ('fluka_S', 'FLUKA S')])
                        ax.text(.97, .69, note, transform=ax.transAxes, ha='right', va='top',
                                fontsize=8, color='#465563', linespacing=1.5)
                    else:
                        note = '\n'.join(f"{label} R80 - FLUKA: {rows[key]['delta_fluka_r80_mm']:+.3f} mm"
                                          for key, label in [('original', 'Original'), ('fluka_S', 'FLUKA S')])
                        ax.text(.98, .96, note, transform=ax.transAxes, ha='right', va='top',
                                fontsize=8, color='#465563')
            pdf.savefig(fig)
            fig.savefig(OUT / f'idd_angle{angle}_fluka_stopping.png', dpi=180)
            fig.savefig(OUT / f'idd_angle{angle}_fluka_stopping.pdf')
            plt.close(fig)
        if len(angles) > 1:
            fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), layout='constrained')
            fig.suptitle('Bone 230 MeV | FLUKA S(E) | Angular grid comparison', fontsize=15)
            for col, component in enumerate(('primary', 'total')):
                fx, fy = references[component]
                for row in range(2):
                    ax = axes[row, col]
                    ax.plot(fx, fy, color='#222222', ls='--', label='FLUKA reference', lw=1.6)
                    for angle, color in zip(angles, ['#007f86', '#6d47a5']):
                        curve = new_curves[angle]
                        ax.plot(curve['depth'], curve[component], color=color,
                                label=f'{angle} x {angle}, FLUKA S(E)', lw=1.7)
                    ax.set(xlim=(0, 40) if row == 0 else (19, 22), ylim=(-.02, 1.06),
                           title=f'{component.title()} — ' + ('full IDD' if row == 0 else 'Bragg peak'),
                           xlabel='Depth (cm)', ylabel='Peak-normalized IDD')
                    ax.grid(alpha=.23)
                    ax.spines[['top', 'right']].set_visible(False)
                    ax.legend(fontsize=8)
            pdf.savefig(fig)
            fig.savefig(OUT / 'idd_fluka_stopping_angle11_vs21.pdf')
            fig.savefig(OUT / 'idd_fluka_stopping_angle11_vs21.png', dpi=180)
            plt.close(fig)
    with (OUT / 'comparison_metrics.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {'angles_completed': angles, 'metrics': all_rows,
               'conventions': ['Full original baseline inputs preserved; only S(E) replaced for both primary and secondary.',
                               'No clipping during transport; displayed negative doses clipped to zero, then each curve peak normalized.',
                               'Primary: primary_continuous; total: primary_material + secondary_material.',
                               'Plateau: 0 < depth < 6 cm; full ranges: 0 < depth <=25 or <=40 cm.',
                               'FLUKA references linearly interpolated to solver depths; equal node weights.',
                               'The 0-40 cm range contains more post-range zero values than 0-25 cm.']}
    (OUT / 'comparison_summary.json').write_text(json.dumps(summary, indent=2))
    for row in all_rows:
        print(json.dumps(row), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angles', type=int, nargs='+', choices=(11, 21), default=[11, 21])
    main(parser.parse_args().angles)
