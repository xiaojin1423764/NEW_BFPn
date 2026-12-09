"""Compare completed depth/energy refinements with the unchanged FLUKA IDD."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_water_dst import normalized, crossing
from run_low_energy_stopping_audit import digest
from run_water230_depth_energy_order import DEFAULT_OUTPUT


def main():
    root = DEFAULT_OUTPUT
    out = root / 'dose_vs_fluka'
    out.mkdir(exist_ok=True)
    refroot = root.parents[3] / 'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230'
    p = np.loadtxt(refroot / 'idd_primary_output.txt')
    t = np.loadtxt(refroot / 'idd_secondary_difference.txt')
    refs = {
        'total': (t[:, 0], normalized(t[:, 3])),
        'primary_eq108': (p[:, 0], normalized(p[:, 1])),
        'secondary_eq109': (t[:, 0], normalized(t[:, 1])),
        'primary_continuous': (p[:, 0], normalized(p[:, 1])),
    }
    experiments = {'depth': [(1000, 500), (2000, 500), (4000, 500)],
                   'energy': [(500, 500), (500, 1000), (500, 2000)]}
    curves = {}
    hashes = {}
    for nx, ng in set(sum(experiments.values(), [])):
        folder = root / f'nx{nx}_ng{ng}'
        assert json.loads((folder / 'status.json').read_text())['complete']
        path = folder / 'dose_components_audit.csv'
        d = np.genfromtxt(path, delimiter=',', names=True)
        assert len(d) == nx and all(np.isfinite(d[k]).all() for k in d.dtype.names)
        x = d['depth_cm']
        np.testing.assert_allclose(x, np.arange(1, nx + 1) * 40 / nx, atol=1e-11)
        raw = {'total': d['primary_material'] + d['secondary_material'],
               'primary_eq108': d['primary_material'],
               'secondary_eq109': d['secondary_material'],
               'primary_continuous': d['primary_continuous']}
        np.testing.assert_allclose(raw['total'], np.loadtxt(folder / 'idd_total_output.txt')[:, 1], atol=1e-10, rtol=0)
        curves[nx, ng] = (x, raw)
        hashes[str(path)] = digest(path)
    rows = []
    common = np.arange(1, 501) * .08
    exports = [common]
    headers = ['depth_cm']
    for component, (fx, fy) in refs.items():
        exports.append(np.interp(common, fx, fy))
        headers.append('fluka_' + component)
    for direction, cases in experiments.items():
        for nx, ng in cases:
            x, raw = curves[nx, ng]
            for component, values in raw.items():
                y = normalized(values)
                fx, fy = refs[component]
                # Normalize at the native peak before selecting common nodes.
                for sampling in ('native_nodes', 'common_500_nodes'):
                    xx = x if sampling == 'native_nodes' else common
                    yy = y if sampling == 'native_nodes' else np.interp(common, x, y)
                    if sampling == 'common_500_nodes':
                        np.testing.assert_allclose(xx, x[nx // 500 - 1::nx // 500], atol=1e-11)
                    ref = np.interp(xx, fx, fy)
                    delta = 100 * (yy - ref)
                    plateau = (xx > 0) & (xx < min(6, crossing(fx, fy, .5, distal=False))) & (ref > .1)
                    rows.append({'direction': direction, 'nx': nx, 'ng': ng,
                        'component': component, 'sampling': sampling,
                        'full_mae_pp': float(np.mean(abs(delta))),
                        'full_rmse_pp': float(np.sqrt(np.mean(delta**2))),
                        'plateau_mae_pp': float(np.mean(abs(delta[plateau]))),
                        'plateau_rmse_pp': float(np.sqrt(np.mean(delta[plateau]**2))),
                        'raw_peak': float(max(values)), 'peak_depth_cm': float(x[np.argmax(values)]),
                        'delta_r80_mm': 10 * (crossing(x, y, .8) - crossing(fx, fy, .8)),
                        'nodes': len(xx), 'plateau_nodes': int(plateau.sum())})
                exports.extend((np.interp(common, x, values), np.interp(common, x, y)))
                headers.extend((f'{direction}_nx{nx}_ng{ng}_{component}_raw',
                                f'{direction}_nx{nx}_ng{ng}_{component}_normalized'))
    with (out / 'metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    np.savetxt(out / 'curves_common_grid.csv', np.column_stack(exports), delimiter=',', header=','.join(headers), comments='')
    with PdfPages(out / 'idd_and_errors.pdf') as pdf:
        for direction, cases in experiments.items():
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
            fig.suptitle(f'Water230 PCG11 | {direction} refinement | own-peak normalization')
            for col, component in enumerate(('total', 'primary_continuous')):
                fx, fy = refs[component]
                for row in (0, 1):
                    ax = axes[row, col]
                    ax.plot(fx, fy, 'k--', label='FLUKA')
                    for nx, ng in cases:
                        x, raw = curves[nx, ng]
                        ax.plot(x, normalized(raw[component]), label=f'Nx={nx}, Ng={ng}', lw=1.2)
                    ax.set(xlim=(0, 40) if row == 0 else (31, 34), ylim=(-.02, 1.06),
                           xlabel='Depth (cm)', ylabel='Normalized IDD', title=component)
                    ax.grid(alpha=.25)
                    if row == 0: ax.legend(fontsize=8)
            pdf.savefig(fig)
            fig.savefig(out / f'{direction}_idd.png', dpi=150)
            plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
        fig.suptitle('Water230 total dose vs FLUKA | same 500 depth nodes | errors in pp')
        for col, (direction, cases) in enumerate(experiments.items()):
            selected = [r for r in rows if r['direction'] == direction and r['component'] == 'total' and r['sampling'] == 'common_500_nodes']
            xx = [r['nx' if direction == 'depth' else 'ng'] for r in selected]
            for row, scope in enumerate(('full', 'plateau')):
                ax = axes[row, col]
                for metric in ('mae', 'rmse'):
                    ax.plot(xx, [r[f'{scope}_{metric}_pp'] for r in selected], 'o-', label=metric.upper())
                ax.set(title=f'{direction}, {scope}', xlabel='Nx' if direction == 'depth' else 'Ng', ylabel='Error (pp)', xticks=xx)
                ax.grid(alpha=.25); ax.legend()
        pdf.savefig(fig); fig.savefig(out / 'total_errors.png', dpi=150); plt.close(fig)
    summary = {'metrics': rows, 'inputs_sha256': hashes,
        'reference_sha256': {str(q): digest(q) for q in (refroot / 'idd_primary_output.txt', refroot / 'idd_secondary_difference.txt')},
        'conventions': ['Full interval: 0<x<=40 cm; plateau: 0<x<6 cm, also restricted by reference proximal half maximum and >10% reference dose.',
            'Clip negatives and independently normalize each curve by its native-grid peak; no depth shift.',
            'Main sampling uses identical 500 coincident depth nodes (0.08,...,40 cm); native-node metrics also supplied.',
            'Total = primary_material + secondary_material (Eq.10.8+10.9). Primary continuous matches earlier primary-report convention.',
            'Secondary reference is FLUKA total minus primary, independently peak-normalized; not a separate transport-order tally.']}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    lines = ['# Water230 PCG11: dose errors vs FLUKA', '', *summary['conventions'], '',
        'Errors below use the same 500 depth nodes for all cases. Units: percentage points (pp).', '',
        '| Direction | Nx | Ng | Component | Full MAE | Full RMSE | Plateau MAE | Plateau RMSE |',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for r in rows:
        if r['sampling'] == 'common_500_nodes':
            lines.append(f"| {r['direction']} | {r['nx']} | {r['ng']} | {r['component']} | {r['full_mae_pp']:.6f} | {r['full_rmse_pp']:.6f} | {r['plateau_mae_pp']:.6f} | {r['plateau_rmse_pp']:.6f} |")
    lines += ['', 'metrics.csv also contains native-depth-node errors, raw peak, peak position and R80 shift.',
              'idd_and_errors.pdf contains IDD curves and total-dose error trends. No transport reruns or input changes.']
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    for r in rows:
        if r['component'] == 'total': print(json.dumps(r))


if __name__ == '__main__':
    main()
