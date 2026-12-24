#!/usr/bin/env python3
"""Compare existing 128/500-group runs with the complete 1000-group runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def comparable_command(command):
    result = []
    i = 1
    while i < len(command):
        if command[i] in ('--ng', '--output-dir'):
            i += 2
        else:
            try:
                result.append(float(command[i]))
            except ValueError:
                result.append(command[i])
            i += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new', type=Path, default=HERE/'results/water100-ng1000')
    parser.add_argument('--coarse', type=Path, default=HERE/'results/water100-full')
    parser.add_argument('--medium', type=Path, default=HERE/'results/audit-ng500')
    parser.add_argument('--fluka', type=Path, default=HERE/'results/fluka-water100')
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    rows, missing = [], []
    for row, case in enumerate(('radial', 'tilted')):
        reference = np.loadtxt(args.fluka/case/'idd_total.csv', delimiter=',')
        x, y = reference[:, 0], reference[:, 1]
        mask = (x >= 0) & (x <= 10)
        baseline = json.loads((args.coarse/case/'run_manifest.json').read_text())
        for count, root, color in ((128, args.coarse, 'C0'),
                                   (500, args.medium, 'C1'),
                                   (1000, args.new, 'C2')):
            folder = root/case
            if not folder.exists() and count == 500:
                missing.append(f'{case}: no existing full Ng=500 run')
                continue
            manifest = json.loads((folder/'run_manifest.json').read_text())
            if manifest['status'] != 'complete':
                raise ValueError(f'Incomplete run: {folder}')
            assert manifest['inputs_sha256'] == baseline['inputs_sha256']
            assert manifest['binary_sha256'] == baseline['binary_sha256']
            assert manifest['geometry'] == baseline['geometry']
            assert comparable_command(manifest['command']) == comparable_command(baseline['command'])
            values = np.loadtxt(folder/'idd_total_output.txt')
            xp, yp = values[:, 0], values[:, 1]
            interpolated = np.interp(x, xp, yp)
            error = 100*(interpolated/yp.max()-y/y.max())
            peak = int(yp.argmax())
            rows.append(dict(case=case, groups=count, peak_depth_cm=float(xp[peak]),
                peak_value=float(yp[peak]), minimum=float(yp.min()),
                integrated_score=float(yp.sum()*np.median(np.diff(xp))),
                peak_shift_mm=float(10*(xp[peak]-x[y.argmax()])),
                MAE_0_10_pp=float(np.abs(error[mask]).mean()),
                RMSE_0_10_pp=float(np.sqrt(np.mean(error[mask]**2)))))
            axes[row, 0].plot(xp, yp, color=color, label=f'BFP Ng={count}')
            axes[row, 1].plot(xp, yp/yp.max(), color=color, label=f'BFP Ng={count}')
        axes[row, 0].plot(x, y, 'k--', label='FLUKA total')
        axes[row, 1].plot(x, y/y.max(), 'k--', label='FLUKA total')
        axes[row, 0].set(xlim=(0, 11), ylabel='IDD [MeV cm²/g/incident proton]',
                         title=f'{case}: absolute score')
        axes[row, 1].set(xlim=(6.5, 9), ylabel='Independently peak-normalized IDD',
                         title=f'{case}: peak shape')
        for ax in axes[row]:
            ax.set_xlabel('AB depth [cm]')
            ax.grid(alpha=.25)
            ax.legend(fontsize=9)
    fig.suptitle('Water 100 MeV, R=20 cm: energy-grid comparison\n'
                 'Fixed coefficients, ds≈0.02 cm, Ny=Nz=24, 5×5 angles; raw signed scores')
    for suffix in ('pdf', 'png'):
        fig.savefig(args.new/f'energy_grid_comparison.{suffix}', dpi=180)
    plt.close(fig)
    result = dict(comparability_checks='passed: only Ng and output paths differ',
                  missing_cases=missing, rows=rows)
    (args.new/'energy_grid_metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    with (args.new/'energy_grid_metrics.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
