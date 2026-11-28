"""Plot four IDD pairs and five Eq. (112)/(113) UV dose planes per case."""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'eq112_113_weak_reference_secondary/uv_four_case'
REFERENCE = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous'
CASES = ['water100', 'water230', 'bone100', 'bone230']
PDF_11 = {
    ('water100', 'total'): [-.270, -.231, -.183, +.075, .353, .492, 1.309],
    ('water230', 'total'): [-.944, -.921, -.907, +.027, .664, .792, 1.877],
    ('bone100', 'total'): [+.797, +.832, +.877, +.054, .541, .665, 1.481],
    ('bone230', 'total'): [+2.441, +2.458, +2.516, +.058, .551, .712, 1.541],
    ('water100', 'primary'): [-.241, -.205, -.163, +.066, 1.646, 1.710, 2.497],
    ('water230', 'primary'): [-.584, -.601, -.656, -.098, .161, .206, .576],
    ('bone100', 'primary'): [+.821, +.857, +.896, +.042, 1.890, 2.030, 2.967],
    ('bone230', 'primary'): [+2.671, +2.659, +2.674, -.020, .300, .337, .528],
}
METRIC_NAMES = ['delta_r90_mm', 'delta_r80_mm', 'delta_r50_mm',
                'delta_w80_20_mm', 'plateau_mae_pp', 'plateau_rmse_pp',
                'plateau_max_pp']


def normalized(y):
    positive = np.maximum(y, 0)
    return positive / positive.max()


def crossing(x, y, level, distal=True):
    peak = int(np.argmax(y))
    if distal:
        for i in range(peak, len(y)-1):
            if y[i] >= level >= y[i+1] and y[i] != y[i+1]:
                return float(x[i] + (level-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i]))
    else:
        for i in range(peak-1, -1, -1):
            if y[i] <= level <= y[i+1] and y[i] != y[i+1]:
                return float(x[i] + (level-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i]))
    raise ValueError(f'Missing {"distal" if distal else "proximal"} P{100*level:g}')


fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout='constrained')
total_fig, total_axes = plt.subplots(4, 5, figsize=(14, 10), layout='constrained')
metrics, uv_validation = [], {}
for row, case in enumerate(CASES):
    folder = OUT / case
    status = json.loads((folder / 'status.json').read_text())
    assert status['complete'] and len(status['uv_planes']) == 5
    material, energy = ('water' if case.startswith('water') else 'bone'), int(case[-3:])
    d = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
    x, primary = d['depth_cm'], d['primary_material']
    secondary = d['secondary_material']
    total = primary + secondary
    assert len(x) == 2000 and np.isfinite(np.column_stack([x, primary, secondary, total])).all()
    assert np.allclose(primary, np.loadtxt(folder / 'idd_output.txt')[:, 1], rtol=0, atol=1e-10)
    assert np.allclose(total, np.loadtxt(folder / 'idd_total_output.txt')[:, 1], rtol=0, atol=1e-10)
    uv_validation[case] = {'peak_depth_cm': float(x[np.argmax(total)]), 'planes': []}

    for col, mode in enumerate(['primary', 'total']):
        ax = axes[col, row]
        ref = np.loadtxt(REFERENCE / f'{material}_{energy}' /
                         ('idd_primary_output.txt' if mode == 'primary' else 'idd_secondary_difference.txt'))
        fx = ref[:, 0]
        fy = normalized(ref[:, 1 if mode == 'primary' else 3])
        tx, ty = np.loadtxt(ROOT / 'target' / f'{case}_{mode}.csv', delimiter=',', skiprows=1).T
        raw = primary if mode == 'primary' else total
        ny = normalized(raw)
        ax.plot(fx, fy, 'k--', lw=1, label='FLUKA')
        ax.plot(tx, ty, 'r--', lw=1.2, label='Target PDF')
        ax.plot(x, ny, color='#0072b2', lw=1.25, label='Eq. (112)' if mode == 'primary' else 'Eq. (112)+(113)')
        if mode == 'primary' and energy == 230:
            ax.plot(x, normalized(d['primary_continuous']), color='#348a56', lw=.8,
                    ls=':', label='PDF primary scoring convention')
        ax.set(title=f'{material.title()} {energy} MeV | {mode}', xlim=(0, 10 if energy == 100 else 40),
               ylim=(-.02, 1.06), xlabel='Depth (cm)', ylabel='Normalized IDD')
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, loc='upper left' if energy == 230 else 'lower left')

        # PDF page 2 omits catastrophic-loss scoring in 230 MeV primary only.
        score = normalized(d['primary_continuous']) if mode == 'primary' and energy == 230 else ny
        p50 = crossing(fx, fy, .5, distal=False)
        ref_on_x = np.interp(x, fx, fy)
        plateau = (x > 0) & (x < min(6.0, p50)) & (ref_on_x > .1)
        delta = 100 * (score[plateau] - ref_on_x[plateau])
        values = [10 * (crossing(x, score, level)-crossing(fx, fy, level)) for level in (.9, .8, .5)]
        values += [10 * ((crossing(x, score, .2)-crossing(x, score, .8))
                         -(crossing(fx, fy, .2)-crossing(fx, fy, .8))),
                   float(np.mean(abs(delta))), float(np.sqrt(np.mean(delta**2))), float(max(abs(delta)))]
        item = {'case': case, 'mode': mode,
                'primary_scoring': 'continuous_without_loss' if mode == 'primary' and energy == 230 else 'Eq112',
                'plateau_nodes': int(plateau.sum())}
        item.update(zip(METRIC_NAMES, values))
        item.update({f'pdf_page2_{name}': value for name, value in zip(METRIC_NAMES, PDF_11[(case, mode)])})
        item.update({f'minus_pdf_page2_{name}': actual-value
                     for name, actual, value in zip(METRIC_NAMES, values, PDF_11[(case, mode)])})
        metrics.append(item)

    planes = []
    for name in status['uv_planes']:
        m = re.search(r'_x([0-9]+\.[0-9]+)\.csv$', name)
        assert m
        depth = float(m.group(1))
        data = np.genfromtxt(folder / name, delimiter=',', names=True)
        assert len(data) == 121 and np.isfinite(np.column_stack([data[k] for k in data.dtype.names])).all()
        p = data['primary_eq112'].reshape(11, 11)
        s = data['secondary_eq113'].reshape(11, 11)
        t = data['total_eq112_113'].reshape(11, 11)
        assert np.allclose(p+s, t, rtol=0, atol=1e-12)
        index = int(np.argmin(abs(x-depth)))
        assert abs(x[index]-depth) < 1e-6
        du, dv = data['u'][1]-data['u'][0], data['v'][11]-data['v'][0]
        rp, rt = float(p.sum()*du*dv-primary[index]), float(t.sum()*du*dv-total[index])
        assert abs(rp) < 1e-8 and abs(rt) < 1e-8
        negative = {}
        for component, values in [('primary', p), ('secondary', s), ('total', t)]:
            clipped = np.maximum(values, 0)
            negative[component] = {
                'negative_cells': int(np.count_nonzero(values < 0)),
                'minimum_raw': float(values.min()),
                'clipped_integral_increase': float((clipped-values).sum()*du*dv),
            }
        uv_validation[case]['planes'].append({'file': name, 'depth_cm': depth,
            'primary_integral_residual': rp, 'total_integral_residual': rt,
            'display_clipping': negative})
        planes.append((depth, [p, s, t]))

    uv_fig, uv_axes = plt.subplots(3, 5, figsize=(14, 8.5), layout='constrained')
    extent = [data['u'].min()-du/2, data['u'].max()+du/2,
              data['v'].min()-dv/2, data['v'].max()+dv/2]
    for mode_row, label in enumerate(['Primary Eq. (112)', 'Secondary Eq. (113)', 'Total Eq. (112)+(113)']):
        maps = [np.maximum(plane[1][mode_row], 0) for plane in planes]
        vmax = max(a.max() for a in maps)
        for col, (depth, variants) in enumerate(planes):
            ax = uv_axes[mode_row, col]
            image = ax.imshow(maps[col], origin='lower', extent=extent,
                              interpolation='nearest', cmap='viridis', vmin=0, vmax=vmax)
            ax.set(title=f'x = {depth:.2f} cm', xlabel='u', ylabel='v', aspect='equal')
        uv_fig.colorbar(image, ax=uv_axes[mode_row, :], label=f'{label} (negative display values set to 0)', shrink=.76)
    uv_fig.suptitle(f'{material.title()} {energy} MeV | energy and y,z integrated dose')
    uv_fig.savefig(folder / 'uv_dose_3x5.pdf')
    uv_fig.savefig(folder / 'uv_dose_3x5.png', dpi=160)
    plt.close(uv_fig)

    maps = [np.maximum(plane[1][2], 0) for plane in planes]
    vmax = max(a.max() for a in maps)
    for col, (depth, variants) in enumerate(planes):
        ax = total_axes[row, col]
        image = ax.imshow(maps[col], origin='lower', extent=extent,
                          interpolation='nearest', cmap='viridis', vmin=0, vmax=vmax)
        ax.set(title=f'{material.title()} {energy} | {depth:.2f} cm', xlabel='u', ylabel='v', aspect='equal')
    total_fig.colorbar(image, ax=total_axes[row, :], label='Total dose density (negative display values set to 0)', shrink=.7)

table_fig, table_ax = plt.subplots(figsize=(16, 7))
table_ax.set_position([0, 0, 1, 1])
table_ax.axis('off')
table_fig.text(.035, .94, 'Figure 9 | IDD error statistics', fontsize=15, weight='bold')
table_fig.text(.035, .895,
               'Each metric: this run / original PDF page 2 / difference (this run - PDF). '
               'Range and width: mm; plateau errors: percentage points.', fontsize=10)
headers = ['Case', 'Component', 'R90', 'R80', 'R50', 'W80-20',
           'Plateau MAE', 'Plateau RMSE', 'Plateau max']
rows = []
for item in metrics:
    case = item['case']
    rows.append([f'{case[:-3].title()} {case[-3:]} MeV', item['mode'].title()] + [
        f"{item[name]:+.3f}\n{item[f'pdf_page2_{name}']:+.3f}\n"
        f"{item[f'minus_pdf_page2_{name}']:+.3f}" for name in METRIC_NAMES
    ])
table = table_ax.table(cellText=rows, colLabels=headers, cellLoc='center',
                       colWidths=[.16, .105] + [.105] * 7,
                       bbox=[.035, .17, .93, .68])
table.auto_set_font_size(False)
table.set_fontsize(9)
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor('#c9ced2')
    cell.set_linewidth(.45)
    if row == 0:
        cell.set_facecolor('#e4e9eb')
        cell.set_text_props(weight='bold')
    elif row % 2 == 0:
        cell.set_facecolor('#f5f7f7')
table_fig.text(.035, .11,
               'For 230 MeV primary statistics, this run uses continuous dose without catastrophic loss '
               'to match the original PDF convention; the primary curves on page 1 show full Eq. (112).',
               fontsize=9)
table_fig.text(.035, .07,
               'UV heatmaps clip negative values for display only; IDD and statistics use the original signed values.',
               fontsize=9)
with PdfPages(OUT / 'idd_2x4.pdf') as pdf:
    pdf.savefig(fig)
    pdf.savefig(table_fig)
plt.close(table_fig)
fig.savefig(OUT / 'idd_2x4.png', dpi=170)
total_fig.savefig(OUT / 'uv_total_4x5.pdf')
total_fig.savefig(OUT / 'uv_total_4x5.png', dpi=160)
with (OUT / 'pdf_page2_11x11_metrics.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=metrics[0].keys())
    w.writeheader()
    w.writerows(metrics)
(OUT / 'uv_validation.json').write_text(json.dumps(uv_validation, indent=2))
print(json.dumps({'metrics': metrics, 'uv_validation': uv_validation}, indent=2))
