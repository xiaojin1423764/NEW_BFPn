#!/usr/bin/env python3
"""Compare Water100 continuous IDD before and after the primary sigma101 table swap."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from report_water230_matched_integral_20261227 import material_refs

ROOT = Path(__file__).resolve().parent / 'results'
BASE = ROOT / 'water100-paper-T-20261227/angle11/gpu'
CONTROL = ROOT / 'water100-water230-sigma101-control-20261227'
TEST = CONTROL / 'angle11/gpu'
OUT = CONTROL / 'analysis'
X = (np.arange(2000) + .5) * .02


def load(run):
    manifest = json.loads((run / 'run_manifest.json').read_text())
    assert 'Step 2000, t = 40/40' in (run / 'run.log').read_text()
    a = np.genfromtxt(run / 'dose_components_audit.csv', delimiter=',', names=True)
    s = np.genfromtxt(run / 'secondary_score_partition.csv', delimiter=',', names=True)
    for data in (a, s):
        assert len(data) == len(X)
        np.testing.assert_allclose(data['depth_cm'] - .01, X, rtol=0, atol=2e-11)
    np.testing.assert_array_equal(a['secondary_material'], s['secondary_material'])
    sigma = np.genfromtxt(run / 'sigma101_coefficients.csv', delimiter=',', names=True)
    table = np.loadtxt(manifest['environment']['BFPN_WATER230_PRIMARY_SIGMA101'])
    np.testing.assert_allclose(sigma['primary_loss'], table, atol=0, rtol=1e-15)
    p, sec = a['primary_continuous'], s['secondary_continuous']
    assert np.isfinite(p).all() and np.isfinite(sec).all()
    return manifest, sigma, p, p + sec


def peak_pct(y):
    return 100 * np.maximum(y, 0.) / y.max()


def main():
    m0, sig0, p0, t0 = load(BASE)
    m1, sig1, p1, t1 = load(TEST)
    assert [arg if arg != str(BASE) else str(TEST) for arg in m0['command']] == m1['command']
    assert {**m0['environment'], 'BFPN_WATER230_PRIMARY_SIGMA101':
            m1['environment']['BFPN_WATER230_PRIMARY_SIGMA101']} == m1['environment']
    for field in ('E_mid', 'secondary_loss', 'old_source'):
        np.testing.assert_array_equal(sig0[field], sig1[field])
    for f in ('straggling_audit.csv', 'stopping_faces_audit.csv',
              'secondary_kernel_audit.csv', 'weak_source_energy_audit.csv'):
        assert (BASE / f).read_bytes() == (TEST / f).read_bytes(), f
    fp, ft = material_refs('water100')
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27), layout='constrained', sharex=True)
    fig.suptitle('Water100 · 11×11 · paper T · only primary removal table changed')
    for row, (part, ref, base, test) in enumerate((('Primary', fp, p0, p1), ('Total', ft, t0, t1))):
        for label, y in (('Water100 table', base), ('Water230 table', test)):
            abs_err, norm_err = y - ref, peak_pct(y) - peak_pct(ref)
            rows.append(dict(score=part, sigma101=label, MAE_pp=np.mean(np.abs(norm_err)),
                             RMSE_pp=np.sqrt(np.mean(norm_err**2)),
                             MAE_MeV_per_cm=np.mean(np.abs(abs_err)),
                             RMSE_MeV_per_cm=np.sqrt(np.mean(abs_err**2)),
                             peak_bias_percent=100 * (y.max() / ref.max() - 1),
                             peak_depth_cm=X[y.argmax()]))
        for col, normalized in enumerate((False, True)):
            ax = axes[row, col]
            for label, y, color, style, width in (
                ('FLUKA', ref, '#222222', '--', 1.2),
                ('GPU · Water100 table', base, '#236b9b', '-', 1.65),
                ('GPU · Water230 table', test, '#d65b26', ':', 1.45),
            ):
                ax.plot(X, peak_pct(y) if normalized else y, style, color=color,
                        label=label, lw=width)
            ax.set(xlim=(0, 40), xlabel='Depth (cm)',
                   ylabel='Percent of own peak' if normalized else 'MeV/cm per incident proton',
                   title=f'{part} · ' + ('own peak normalized' if normalized else 'absolute'))
            if normalized:
                ax.yaxis.set_major_formatter(PercentFormatter(100))
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'water100_sigma101_swap_idd.pdf')
    plt.close(fig)
    np.savetxt(OUT / 'water100_sigma101_swap_idd.csv', np.column_stack((X, fp, p0, p1, ft, t0, t1)),
               delimiter=',', comments='', header='depth_cm,FLUKA_primary,base_primary,swap_primary,FLUKA_total,base_total,swap_total')
    with (OUT / 'water100_sigma101_swap_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == '__main__':
    main()
