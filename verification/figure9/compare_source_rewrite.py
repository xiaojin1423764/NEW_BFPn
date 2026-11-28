"""Compare completed source controls using only dose equations (112) and (113)."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'fixed_score_investigation'
OUT.mkdir(exist_ok=True)
RUNS = {
    'shared_table': ROOT / 'paper2000_xy14_angle11/water230',
    'independent_table': ROOT / 'controlled_audit/reference_secondary/water230',
    'weak_source': ROOT / 'controlled_audit/weak_reference_secondary/water230',
}
EDGE = ROOT / 'controlled_audit/weak_edge_mu_neighbor/water230'
if (EDGE / 'status.json').exists() and json.loads((EDGE / 'status.json').read_text()).get('complete'):
    RUNS['edge_mu_sensitivity'] = EDGE
LABELS = {
    'shared_table': 'Original source / shared table',
    'independent_table': 'Original source / independent table',
    'weak_source': 'Weak source / independent table',
    'edge_mu_sensitivity': 'Weak source / one missing mu filled (diagnostic)',
}

def normalized(y):
    return np.maximum(y, 0) / np.maximum(y, 0).max()

def r80(x, y):
    peak = int(np.argmax(y))
    i = peak + int(np.flatnonzero(y[peak:] <= .8)[0])
    return float(np.interp(.8, y[i-1:i+1][::-1], x[i-1:i+1][::-1]))

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
target = {}
for mode in ['primary', 'total']:
    target[mode] = np.loadtxt(ROOT / 'target' / f'water230_{mode}.csv',
                              delimiter=',', skiprows=1).T
base = None
metrics, validation = [], {}
for name, folder in RUNS.items():
    status = folder / 'status.json'
    if status.exists():
        assert json.loads(status.read_text())['complete']
    d = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
    assert len(d) == 2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    if base is None:
        base = d
    x, p, s = d['depth_cm'], d['primary_material'], d['secondary_material']
    t = p + s
    saved_p = np.loadtxt(folder / 'idd_output.txt')[:, 1]
    saved_t = np.loadtxt(folder / 'idd_total_output.txt')[:, 1]
    assert np.array_equal(p, saved_p) and np.array_equal(t, saved_t)
    validation[name] = {
        'rows': len(d),
        'primary_max_abs_change': float(abs(p - base['primary_material']).max()),
        'primary_sha256': hashlib.sha256((folder / 'idd_output.txt').read_bytes()).hexdigest(),
        'primary_raw_integral': float(np.trapezoid(p, x)),
        'secondary_raw_integral': float(np.trapezoid(s, x)),
        'total_raw_integral': float(np.trapezoid(t, x)),
    }
    for mode, raw in [('primary', p), ('total', t)]:
        y = normalized(raw)
        tx, ty = target[mode]
        keep = (tx >= x[0]) & (tx <= x[-1])
        err = 100 * (np.interp(tx[keep], x, y) - ty[keep])
        k = int(np.argmax(abs(err)))
        metrics.append({
            'variant': name, 'mode': mode,
            'max_error_pp': float(abs(err[k])),
            'max_error_depth_cm': float(tx[keep][k]),
            'signed_error_at_max_pp': float(err[k]),
            'rmse_pp': float(np.sqrt(np.mean(err**2))),
            'r80_error_mm': 10 * (r80(x, y) - r80(tx, ty)),
            'raw_peak': float(raw.max()),
        })
        if mode == 'total':
            style = {'color': '#555555', 'linestyle': ':'} if name == 'edge_mu_sensitivity' else {}
            axes[0, 1].plot(x, y, label=LABELS[name], lw=1.3, **style)
            axes[1, 0].plot(tx[keep], err, label=LABELS[name], lw=1.2, **style)
    style = {'color': '#555555', 'linestyle': ':'} if name == 'edge_mu_sensitivity' else {}
    axes[1, 1].plot(x, s, label=LABELS[name], lw=1.3, **style)

axes[0, 0].plot(base['depth_cm'], normalized(base['primary_material']),
                label='Primary Eq. (112), all runs', color='#0072b2')
for ax, mode in [(axes[0, 0], 'primary'), (axes[0, 1], 'total')]:
    ax.plot(*target[mode], 'r--', label='Target PDF red trace', lw=1.3)
    ax.set(ylabel='Normalized IDD', ylim=(-.02, 1.06))
axes[0, 0].set_title('Primary Eq. (112): target excludes loss scoring')
axes[0, 1].set_title('Total: raw Eq. (112) + Eq. (113), then normalize')
axes[1, 0].axhline(0, color='k', lw=.6)
axes[1, 0].set(title='Total minus target PDF at trace vertices', ylabel='Difference (percentage points)')
axes[1, 1].set(title='Secondary Eq. (113), before normalization', ylabel='Raw secondary dose (solver units)')
for ax in axes.flat:
    ax.set(xlabel='Depth (cm)', xlim=(0, 40))
    ax.grid(alpha=.2)
    ax.legend(fontsize=7, loc='best')
fig.savefig(OUT / 'source_rewrite_comparison.pdf')
fig.savefig(OUT / 'source_rewrite_comparison.png', dpi=180)
with (OUT / 'source_rewrite_metrics.csv').open('w') as f:
    w = csv.DictWriter(f, fieldnames=metrics[0].keys())
    w.writeheader()
    w.writerows(metrics)
result = {
    'formula': 'Primary Eq112; secondary Eq113; add raw doses before peak normalization.',
    'validation': validation, 'metrics': metrics,
    'caveats': [
        'Primary target omits catastrophic-loss scoring; primary comparison uses different definitions.',
        'Error statistics use extracted PDF vector vertices, not a continuous error supremum.',
        'Raw integrals over 0.02..40 cm are scoring diagnostics, not complete energy closure.',
    ],
}
(OUT / 'source_rewrite_validation.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
