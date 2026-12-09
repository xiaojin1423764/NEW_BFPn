"""Compare complete DST + FLUKA S water curves with FLUKA and original Q1 runs."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from prepare_water_dst_angle import BASE, ROOT

REFERENCE = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous'


def normalized(values):
    values = np.maximum(values, 0)
    return values / values.max()


def crossing(x, y, level, distal=True):
    peak = int(np.argmax(y))
    indices = range(peak, len(y) - 1) if distal else range(peak - 1, -1, -1)
    for i in indices:
        if ((y[i] >= level >= y[i + 1]) if distal else (y[i] <= level <= y[i + 1])) and y[i] != y[i + 1]:
            return float(x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    raise ValueError(f'No crossing at {level}')


def load(folder, energy):
    status = json.loads((folder / 'status.json').read_text())
    assert status['complete'], folder
    d = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
    assert len(d) == 2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    np.testing.assert_allclose(d['depth_cm'][-1], 10 if energy == 100 else 40, atol=1e-10)
    total = d['primary_material'] + d['secondary_material']
    np.testing.assert_allclose(total, np.loadtxt(folder / 'idd_total_output.txt')[:, 1], rtol=0, atol=1e-10)
    return {'depth': d['depth_cm'], 'primary': normalized(d['primary_continuous']),
            'total': normalized(total)}


def main():
    rows = []
    with PdfPages(BASE / 'water_idd_dst_fluka_S.pdf') as pdf:
        for energy in (100, 230):
            curves = {'dst11_fluka_S': load(BASE / f'water{energy}/angle11/fluka_S', energy)}
            for angle in (11, 21):
                name = 'uv_four_case' if angle == 11 else 'uv_four_case_angle21'
                curves[f'q1_{angle}_original_S'] = load(ROOT / f'eq112_113_weak_reference_secondary/{name}/water{energy}', energy)
            fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), layout='constrained')
            fig.suptitle(f'Water {energy} MeV | DST-I + FLUKA S(E) | 2000 / 500 / 11', fontsize=15)
            columns, headers = [], []
            for col, component in enumerate(('primary', 'total')):
                ref = np.loadtxt(REFERENCE / f'water_{energy}' /
                                 ('idd_primary_output.txt' if component == 'primary' else 'idd_secondary_difference.txt'))
                fx, fy = ref[:, 0], normalized(ref[:, 1 if component == 'primary' else 3])
                p50 = crossing(fx, fy, .5, distal=False)
                metrics = {}
                for variant, curve in curves.items():
                    x, y = curve['depth'], curve[component]
                    delta = 100 * (y - np.interp(x, fx, fy))
                    mask = (x > 0) & (x < min(6, p50)) & (np.interp(x, fx, fy) > .1)
                    item = {'case': f'water{energy}', 'component': component, 'variant': variant,
                            'r80_cm': crossing(x, y, .8),
                            'delta_fluka_r80_mm': 10 * (crossing(x, y, .8) - crossing(fx, fy, .8)),
                            'max_difference_pp': float(np.max(np.abs(delta))),
                            'plateau_mae_pp': float(np.mean(np.abs(delta[mask]))),
                            'plateau_rmse_pp': float(np.sqrt(np.mean(delta[mask]**2))),
                            'full_mae_pp': float(np.mean(np.abs(delta))),
                            'full_rmse_pp': float(np.sqrt(np.mean(delta**2)))}
                    metrics[variant] = item
                    rows.append(item)
                x = curves['dst11_fluka_S']['depth']
                if not columns:
                    columns.append(x)
                    headers.append('depth_cm')
                columns.append(np.interp(x, fx, fy))
                headers.append(f'fluka_{component}_normalized')
                for variant, curve in curves.items():
                    np.testing.assert_array_equal(x, curve['depth'])
                    columns.append(curve[component])
                    headers.append(f'{variant}_{component}_normalized')
                for row in (0, 1):
                    ax = axes[row, col]
                    ax.plot(fx, fy, '--', color='black', lw=1.6, label='FLUKA reference')
                    for variant, label, color in (
                        ('q1_11_original_S', 'Q1 + PCG 11x11, original S', '#9a9a9a'),
                        ('q1_21_original_S', 'Q1 + PCG 21x21, original S', '#d4551b'),
                        ('dst11_fluka_S', 'DST-I 11x11, FLUKA S', '#007f86'),
                    ):
                        curve = curves[variant]
                        ax.plot(curve['depth'], curve[component], color=color, lw=1.7, label=label)
                    limits = (0, 10 if energy == 100 else 40) if row == 0 else ((7, 8.2) if energy == 100 else (31, 34))
                    ax.set(xlim=limits, ylim=(-.02, 1.08), xlabel='Depth (cm)', ylabel='Peak-normalized IDD',
                           title=('Primary: continuous score' if component == 'primary' else 'Total: primary + secondary')
                           if row == 0 else 'Bragg peak and distal falloff')
                    ax.grid(alpha=.23)
                    ax.spines[['top', 'right']].set_visible(False)
                    if row == 0:
                        ax.legend(fontsize=8)
                        m = metrics['dst11_fluka_S']
                        ax.text(.025, .975,
                                f"DST + FLUKA S\nR80 difference: {m['delta_fluka_r80_mm']:+.3f} mm\nMax. difference: {m['max_difference_pp']:.3f} pp",
                                transform=ax.transAxes, ha='left', va='top', fontsize=8,
                                bbox={'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': .9})
            np.savetxt(BASE / f'water{energy}_normalized_curves.csv', np.column_stack(columns),
                       delimiter=',', header=','.join(headers), comments='')
            pdf.savefig(fig)
            fig.savefig(BASE / f'water{energy}_idd_dst_fluka_S.pdf')
            fig.savefig(BASE / f'water{energy}_idd_dst_fluka_S.png', dpi=170)
            plt.close(fig)
    with (BASE / 'comparison_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'grid': {'depth_steps': 2000, 'energy_groups': 500, 'angular_nodes_per_axis': 11,
                        'lateral_cells_per_axis': 14},
               'conventions': ['Primary is primary_continuous at both energies; total is primary_material + secondary_material.',
                               'Display negatives clipped, each curve independently peak normalized; no depth shift.',
                               'Both primary and secondary use the FLUKA PWATER stopping table.',
                               'DST uses water density and water transport cross section, with dt=0.005/0.02 cm.',
                               'Q1 versus DST + FLUKA S changes angular method and stopping together; it is not an S-only comparison.'],
               'metrics': rows}
    (BASE / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for row in rows:
        if row['variant'] == 'dst11_fluka_S':
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
