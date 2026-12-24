#!/usr/bin/env python3
"""Summarize fixed-coefficient controls and reconstruction sensitivity."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_sphere import HERE, SphereGeometry, ab_bin_fractions


def metrics(curve):
    x, y = curve.T
    widths = np.diff(x)
    dx = float(np.median(widths))
    return dict(peak_cm=float(x[np.argmax(y)]), peak=float(y.max()),
                minimum=float(y.min()), integral=float(y.sum()*dx))


def projection(folder, factors):
    """Change reconstruction support only, never the evolved state."""
    manifest = json.loads((folder/'run_manifest.json').read_text())
    cmd = manifest['command']
    geometry = SphereGeometry(20, 10, 0)
    dy = float(cmd[cmd.index('--ly')+1])/int(cmd[cmd.index('--ny')+1])
    ds = float(cmd[cmd.index('--lx')+1])/int(cmd[1])
    edges = np.linspace(0, 40, 2001)
    rows = np.loadtxt(folder/'sphere_dose_planes.csv', delimiter=',', skiprows=1)
    unique, starts, counts = np.unique(rows[:, 0], return_index=True, return_counts=True)
    values = np.zeros((len(factors), 2000))
    for s, start, count in zip(unique, starts, counts):
        slab = rows[start:start+count]
        y, iy = np.unique(slab[:, 1], return_inverse=True)
        score = np.bincount(iy, weights=slab[:, 4], minlength=len(y))
        for j, factor in enumerate(factors):
            fractions = ab_bin_fractions(geometry, s-ds, s, y, dy*factor, edges)
            values[j] += fractions.T@score*ds/.02
    curves = [np.column_stack(((edges[1:]+edges[:-1])/2, v)) for v in values]
    reference = np.loadtxt(folder/'idd_total_output.txt')
    assert np.allclose(curves[0], reference, rtol=1e-10, atol=1e-10)
    for v in values[1:]:
        assert np.isclose(v.sum(), values[0].sum(), rtol=1e-11)
    return curves


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE/'results/discrepancy-audit')
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    summary = {'note': 'Raw signed curves. Fixed material coefficients; primary-only controls end at s=12 cm.',
               'runs': {}, 'reconstruction_only': {}, 'initial_energy': {}}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    full_folders = [('Full model, Ng=128', HERE/'results/water100-full/radial'),
                    ('Full model, Ng=500', HERE/'results/audit-ng500/radial')]
    for label, folder in full_folders:
        if not (folder/'idd_total_output.txt').exists():
            continue
        a = np.loadtxt(folder/'idd_total_output.txt')
        summary['runs'][label] = metrics(a)
        reference = np.loadtxt(HERE/'results/fluka-water100/radial/idd_total.csv', delimiter=',')
        mask = (reference[:, 0] >= 0) & (reference[:, 0] <= 10)
        predicted = np.interp(reference[mask, 0], a[:, 0], a[:, 1])
        normalized_error = 100*(predicted/a[:, 1].max()-reference[mask, 1]/reference[:, 1].max())
        summary['runs'][label]['MAE_0_10_pp'] = float(np.abs(normalized_error).mean())
        summary['runs'][label]['RMSE_0_10_pp'] = float(np.sqrt((normalized_error**2).mean()))
        axes[0, 0].plot(a[:, 0], a[:, 1], label=label)
        comp = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        ds = float(np.median(np.diff(comp['depth_cm'])))
        summary['runs'][label]['beam_component_integrals'] = {
            field: float(comp[field].sum()*ds) for field in comp.dtype.names if field != 'depth_cm'}
    fluka = np.loadtxt(HERE/'results/fluka-water100/radial/idd_total.csv', delimiter=',')[:, :2]
    summary['fluka_total'] = metrics(fluka)
    axes[0, 0].plot(fluka[:, 0], fluka[:, 1], 'k--', label='FLUKA total')
    axes[0, 0].set(title='Total score: energy resolution', xlim=(6.5, 9))
    for folder in sorted(out.glob('*')):
        if not folder.is_dir() or not (folder/'idd_beam.csv').exists():
            continue
        a = np.loadtxt(folder/'idd_beam.csv', delimiter=',')[:, :2]
        summary['runs'][folder.name] = dict(beam=metrics(a), ab=metrics(np.loadtxt(folder/'idd_output.txt')))
        target = axes[1, 0] if folder.name.startswith('axis_') else axes[0, 1]
        target.plot(a[:, 0], a[:, 1], label=folder.name.replace('primary_', '').replace('axis_ng', 'Ng='))
    axes[0, 1].set(title='Primary equation: spatial / energy / angle / step controls', xlim=(6.5, 9))
    axes[1, 0].set(title='Primary equation, angle and transverse transport disabled', xlim=(6.5, 9))
    fv_path = HERE.parent/'figure9/independent_energy_reference/water_100/paper_water_230_stopping001_PWATER_GETLET/ng64000_dx0.005.csv'
    fv = np.loadtxt(fv_path, delimiter=',', skiprows=1)[:, :2]
    axes[1, 0].plot(fv[:, 0], fv[:, 1], 'k--', label='Independent FV, Ng=64000, ds=0.005')
    summary['independent_FV'] = dict(path=str(fv_path), **metrics(fv),
        note='Same S/T and original sigma table; FV uses piecewise constant sigma instead of CUDA interpolation.')
    summary['axis_vs_FV'] = {}
    for folder in sorted(out.glob('axis_*')):
        if not (folder/'idd_beam.csv').exists():
            continue
        a = np.loadtxt(folder/'idd_beam.csv', delimiter=',')
        mask = a[:, 0] <= 10
        error = a[mask, 1]-np.interp(a[mask, 0], fv[:, 0], fv[:, 1])
        summary['axis_vs_FV'][folder.name] = dict(
            RMSE_absolute_0_10=float(np.sqrt(np.mean(error**2))),
            maximum_absolute_0_10=float(np.abs(error).max()))
    summary['primary_vs_coupled'] = {}
    for name, full in [('primary_coarse', full_folders[0][1]), ('primary_ng500', full_folders[1][1])]:
        if not (out/name/'idd_beam.csv').exists() or not (full/'idd_beam.csv').exists():
            continue
        a = np.loadtxt(out/name/'idd_beam.csv', delimiter=',')[:, :2]
        b = np.loadtxt(full/'idd_beam.csv', delimiter=',')[:len(a), :2]
        discrepancy = float(np.abs(a-b).max())
        assert discrepancy < 1e-8
        summary['primary_vs_coupled'][name] = dict(maximum_absolute=discrepancy)
    factors = [1, .5, .25, 1e-8]
    curves = projection(full_folders[0][1], factors)
    for factor, a in zip(factors, curves):
        label = f'dy support x {factor:g}' if factor > 1e-7 else 'Nodal y support (diagnostic only)'
        summary['reconstruction_only'][label] = metrics(a)
        axes[1, 1].plot(a[:, 0], a[:, 1], label=label)
        np.savetxt(out/f'reconstruction_{factor:g}.csv', a, delimiter=',', header='AB_depth_cm,total_score')
    if (full_folders[1][1]/'idd_total_output.txt').exists():
        refined = projection(full_folders[1][1], [1, 1e-8])
        summary['reconstruction_refined_ng500'] = {
            'original_support': metrics(refined[0]),
            'nodal_support_diagnostic_only': metrics(refined[1])}
    axes[1, 1].set(title='Same coarse state: AB reconstruction sensitivity', xlim=(6.5, 9))
    for ng in (128, 500, 1000):
        de = 259/ng
        e = 1+(np.arange(ng)+.5)*de
        mass = np.exp(-.5*(e-100)**2)
        mass /= mass.sum()
        mean = float(e@mass)
        summary['initial_energy'][str(ng)] = dict(dE_MeV=de, mean_MeV=mean,
            represented_sigma_MeV=float(np.sqrt(((e-mean)**2)@mass+de**2/12)))
    for ax in axes.flat:
        ax.set(xlabel='Depth [cm]', ylabel='Raw score [MeV cm2 / g / incident proton]')
        ax.grid(alpha=.25)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)
    for ax in (axes[0, 0], axes[1, 1]):
        ax.set_xlabel('AB depth [cm]')
    for ax in (axes[0, 1], axes[1, 0]):
        ax.set_xlabel('Beam depth s [cm]')
    fig.suptitle('Water 100 MeV, R=20 cm, radial incidence: discrepancy audit\n'
                 'Primary-only panels compare the same functional, not FLUKA particle labels')
    fig.tight_layout()
    for suffix in ('pdf', 'png'):
        fig.savefig(out/f'discrepancy_audit.{suffix}', dpi=170)
    (out/'metrics.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
