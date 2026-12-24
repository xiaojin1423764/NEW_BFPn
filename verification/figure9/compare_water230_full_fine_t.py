#!/usr/bin/env python3
"""Compare full Water230 IDD from the measured-T run, control, and FLUKA."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_dose_formula_matrix import COMPONENTS, errors, refs
from analyze_water_dst import normalized
from run_water230_full_fine_t import BASE, digest, write


def analyze(work, historical_only=False):
    out = work / ('comparison_historical' if historical_only else 'comparison')
    out.mkdir(exist_ok=True)
    runs = [('new_T', 'New FLUKA T', '#007f86', '-', 1.7),
            ('old_T_control', 'Eq. (27) T, same solver', '#ca541c', '--', 1.3),
            ('historical_baseline', 'Historical baseline', '#727272', ':', 1.1)]
    if historical_only:
        runs.pop(1)
    data = {}
    manifests = {}
    for key, *_ in runs:
        folder = BASE if key == 'historical_baseline' else work / key
        status = json.loads((folder / 'status.json').read_text())
        if key != 'historical_baseline':
            assert status['complete'] and status['steps'] == 2000
            assert digest(folder / 'dose_components_audit.csv') == status['output_sha256']['dose_components_audit.csv']
        data[key] = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
        assert all(np.isfinite(data[key][field]).all() for field in data[key].dtype.names)
        np.testing.assert_allclose(data[key]['depth_cm'], np.arange(1, 2001)*.02, rtol=0, atol=2e-11)
        manifests[key] = str(folder / 'run_manifest.json')
    if not historical_only:
        new, old = (json.loads(Path(manifests[key]).read_text()) for key in ('new_T', 'old_T_control'))
        assert new['binary_sha256'] == old['binary_sha256']
        new_cmd = new['command'].copy()
        old_cmd = old['command'].copy()
        def pop_option(cmd, opt):
            i = cmd.index(opt)
            opt_arg = cmd[i+1]
            del cmd[i:i+2]
            return opt_arg
        new_hashes = new['inputs_sha256'].copy()
        new_hashes.pop(pop_option(new_cmd, '--straggling-table'))
        for cmd in (new_cmd, old_cmd):
            pop_option(cmd, '--output-dir')
        assert new_cmd == old_cmd and new_hashes == old['inputs_sha256']

    fx, reference, reference_hashes = refs('water230')
    x = data['new_T']['depth_cm']
    rows = []
    columns = {'depth_cm': x}
    for component, (field, _) in COMPONENTS.items():
        fy = reference[component]
        target_raw = np.interp(x, fx, fy)
        target = 100 * np.interp(x, fx, normalized(fy))
        columns[f'FLUKA_{component}_MeV_per_cm'] = target_raw
        rows.append(dict(component=component, model='FLUKA', raw_peak_MeV_per_cm=float(fy.max()),
                         peak_depth_cm=float(fx[fy.argmax()]), mae_pp=None, rmse_pp=None,
                         raw_mae_MeV_per_cm=None, raw_rmse_MeV_per_cm=None))
        for key, *_ in runs:
            y = data[key][field]
            y_norm = 100 * normalized(y)
            mae, rmse = errors(y_norm, target)
            raw_mae, raw_rmse = errors(y, target_raw)
            columns[f'{key}_{component}_MeV_per_cm'] = y
            rows.append(dict(component=component, model=key, raw_peak_MeV_per_cm=float(y.max()),
                             peak_depth_cm=float(x[y.argmax()]), mae_pp=mae, rmse_pp=rmse,
                             raw_mae_MeV_per_cm=raw_mae, raw_rmse_MeV_per_cm=raw_rmse))
    with (out / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savetxt(out / 'curves.csv', np.column_stack(list(columns.values())), delimiter=',',
               header=','.join(columns), comments='')
    write(out / 'comparison.json', dict(
        metrics=rows, reference_sha256=reference_hashes, manifests=manifests,
        convention='MAE and RMSE in pp over x=0.02:0.02:40 cm. Clip negative dose, normalize to each curve native peak, then interpolate FLUKA; no depth shift. FLUKA primary and total−primary are references for Eq. (10.8) and Eq. (10.9).',
        historical_baseline='Illustrative only; its solver predates the cuboid audit fixes.'))
    with PdfPages(out / 'IDD_comparison.pdf') as pdf:
        for page in ('raw', 'zoom', 'normalized'):
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
            fig.suptitle('Water 230 MeV | 2000 depth steps / 500 energies / 11×11 angles / 14×14 transverse grid')
            for ax, (component, (field, title)) in zip(axes.flat, COMPONENTS.items()):
                fy = reference[component]
                ax.plot(fx, 100*normalized(fy) if page == 'normalized' else fy,
                        color='black', lw=1.2, zorder=2,
                        label='FLUKA total − primary' if component == 'secondary_eq109' else 'FLUKA')
                for key, label, color, style, width in runs[::-1]:
                    y = data[key][field]
                    ax.plot(x, 100*normalized(y) if page == 'normalized' else y,
                            color=color, ls=style, lw=width, label=label)
                peak = float(fx[fy.argmax()])
                ax.set(title=title, xlabel='Depth (cm)',
                       ylabel='Peak-normalized IDD (%)' if page == 'normalized' else 'IDD (MeV/cm/incident proton)',
                       xlim=(max(0, peak - 3), min(40, peak + 1.5)) if page == 'zoom' else (0, 40))
                ax.grid(alpha=.23)
                ax.legend(fontsize=8)
            pdf.savefig(fig)
            if page in ('raw', 'zoom'):
                fig.savefig(out / f'IDD_{page}.png', dpi=160)
            plt.close(fig)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('--historical-only', action='store_true', help='omit the same-solver control')
    args = parser.parse_args()
    for row in analyze(args.workspace.resolve(), args.historical_only):
        print(row)
