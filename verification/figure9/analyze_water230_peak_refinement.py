"""Diagnose peak growth using existing runs; integrate linear reconstructions into bins."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_water_dst import crossing
from run_water230_depth_energy_order import DEFAULT_OUTPUT
from run_low_energy_stopping_audit import ROOT, digest


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def integral_at(x, y, points):
    """Exact primitive of the piecewise linear reconstruction, without extrapolation."""
    points = np.asarray(points)
    assert points.min() >= x[0] - 1e-10 and points.max() <= x[-1] + 1e-10
    slopes = np.diff(y) / np.diff(x)
    cumulative = np.r_[0., np.cumsum(np.diff(x) * (y[1:] + y[:-1]) / 2)]
    indices = np.clip(np.searchsorted(x, points, side='right') - 1, 0, len(x)-2)
    dx = points - x[indices]
    return cumulative[indices] + y[indices]*dx + slopes[indices]*dx**2/2


def bins(x, y, edges):
    result = np.diff(integral_at(x, y, edges)) / np.diff(edges)
    np.testing.assert_allclose(np.sum(result*np.diff(edges)),
                               np.diff(integral_at(x, y, edges[[0, -1]]))[0], atol=1e-10)
    return result


def area(x, y, left, right):
    return float(np.diff(integral_at(x, y, [left, right]))[0])


def main():
    out = DEFAULT_OUTPUT / 'peak_refinement_audit'
    out.mkdir(exist_ok=True)
    refdir = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230'
    p = np.loadtxt(refdir / 'idd_primary_output.txt')
    s = np.loadtxt(refdir / 'idd_secondary_difference.txt')
    fx = p[:, 0]
    np.testing.assert_allclose(fx, np.arange(4000)*.01+.005, atol=1e-10)
    refs = {'total': 1000*(p[:, 1]+s[:, 1]), 'primary_continuous': 1000*p[:, 1]}
    groups = {
        'depth': [(1000,500,11), (2000,500,11), (4000,500,11)],
        'energy': [(500,500,11), (500,1000,11), (500,2000,11)],
        'angle': [(2000,500,11), (2000,500,21), (2000,500,41)]}
    data, hashes = {}, {}
    for nx, ng, na in sorted(set(sum(groups.values(), []))):
        folder = (DEFAULT_OUTPUT / f'nx{nx}_ng{ng}' if na == 11 else
                  ROOT / f'eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle{na}/fluka_S')
        assert json.loads((folder/'status.json').read_text())['complete']
        path = folder/'dose_components_audit.csv'
        d = np.genfromtxt(path, delimiter=',', names=True)
        assert len(d) == nx and all(np.isfinite(d[k]).all() for k in d.dtype.names)
        x = d['depth_cm']
        parts = {'primary_stopping': d['primary_stopping'],
                 'primary_T_residual': d['primary_continuous']-d['primary_stopping'],
                 'primary_catastrophic': d['primary_material']-d['primary_continuous'],
                 'secondary_material': d['secondary_material']}
        total = d['primary_material']+d['secondary_material']
        np.testing.assert_allclose(sum(parts.values()), total, atol=1e-10)
        data[nx,ng,na] = (x, {'total': total, 'primary_continuous': d['primary_continuous'],
                             **parts, 'source_energy_diagnostic': d['source_energy']})
        hashes[str(path)] = digest(path)
    # Independent checks of the reconstruction/integration, including subcell edges.
    tx = np.array([0., .3, 1.])
    tp = np.array([0., .13, .8, 1.])
    np.testing.assert_allclose(integral_at(tx, 2+3*tx, tp), 2*tp+1.5*tp**2, atol=1e-14)
    metrics, components, changes, bin_rows = [], [], [], []
    for direction, cases in groups.items():
        for case in cases:
            x, curves = data[case]
            base = dict(direction=direction, nx=case[0], ng=case[1], angle=case[2])
            for name in ('total', 'primary_continuous'):
                y = curves[name]; peak = float(max(y)); yn = y/peak
                r = {**base, 'component': name, 'peak': peak,
                     'peak_depth_cm': float(x[np.argmax(y)]),
                     'plateau_mean_0p5_6': area(x,y,.5,6)/5.5,
                     'peak_area_30_35': area(x,y,30,35),
                     'common_domain_area_0p08_40': area(x,y,.08,40),
                     'fwhm_mm': 10*(crossing(x,yn,.5)-crossing(x,yn,.5,False)),
                     'distal_w80_20_mm': 10*(crossing(x,yn,.2)-crossing(x,yn,.8))}
                metrics.append(r)
                for width, stride in ((.01,1), (.08,8)):
                    # Exclude [0,.08]: no saved entrance value, and every run covers this domain.
                    edges = np.arange(8,4001,stride)*.01
                    by = bins(x,y,edges)
                    br = refs[name][8:].reshape(-1,stride).mean(axis=1)
                    assert len(br) == len(by)
                    err = 100*(np.maximum(by,0)/max(by)-np.maximum(br,0)/max(br))
                    bin_rows.append({**base, 'component':name, 'bin_width_cm':width,
                        'peak_binned':float(max(by)),
                        'peak_reduction_percent':float(100*(1-max(by)/peak)),
                        'fluka_peak_binned':float(max(br)),
                        'shape_mae_pp':float(np.mean(abs(err))),
                        'shape_rmse_pp':float(np.sqrt(np.mean(err**2)))})
            for name, y in curves.items():
                components.append({**base, 'component':name,
                    'value_at_total_peak':float(y[np.argmax(curves['total'])]),
                    'area_30_35':area(x,y,30,35),
                    'area_0p08_40':area(x,y,.08,40)})
        a, b = cases[0], cases[-1]
        xa, ca = data[a]; xb, cb = data[b]
        xp = float(xb[np.argmax(cb['total'])])
        for name in cb:
            changes.append({'direction':direction, 'coarse':str(a), 'fine':str(b),
                'component':name, 'fine_total_peak_depth_cm':xp,
                'delta_at_fixed_peak_depth':float(np.interp(xp,xb,cb[name])-np.interp(xp,xa,ca[name])),
                'delta_peak_area_30_35':area(xb,cb[name],30,35)-area(xa,ca[name],30,35),
                'delta_common_domain_area':area(xb,cb[name],.08,40)-area(xa,ca[name],.08,40)})
    for name, rows in [('peak_metrics',metrics),('components',components),
                       ('coarse_fine_changes',changes),('bin_metrics',bin_rows)]:
        write_csv(out/f'{name}.csv',rows)
    with PdfPages(out/'peak_refinement.pdf') as pdf:
        for direction, cases in groups.items():
            fig, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
            fig.suptitle(f'Water230 | {direction} refinement | raw dose; no fitted scale')
            for case in cases:
                x,c = data[case]; label=f'Nx={case[0]}, Ng={case[1]}, angle={case[2]}'
                axes[0,0].plot(x,c['total'],label=label)
                axes[0,1].plot(x,c['total'],label=label)
                edges=np.arange(3000,3501)*.01
                axes[1,0].plot((edges[1:]+edges[:-1])/2,bins(x,c['total'],edges),label=label)
            axes[0,0].set(xlim=(.5,6),title='Entrance / plateau')
            axes[0,1].set(xlim=(31,34),title='Native-node Bragg peak')
            axes[1,0].plot(fx,refs['total'],'k--',label='FLUKA')
            axes[1,0].set(xlim=(31,34),title='Same 0.01 cm depth bins')
            for name in ('primary_stopping','primary_catastrophic','secondary_material','primary_T_residual'):
                xx=np.linspace(30,35,1001)
                xa,ca=data[cases[0]]; xb,cb=data[cases[-1]]
                axes[1,1].plot(xx,np.interp(xx,xb,cb[name])-np.interp(xx,xa,ca[name]),label=name)
            axes[1,1].set(xlim=(30,35),title='Fine minus coarse: component changes')
            for ax in axes.flat:
                ax.set(xlabel='Depth (cm)',ylabel='MeV / cm / incident proton')
                ax.grid(alpha=.25); ax.legend(fontsize=7)
            pdf.savefig(fig); fig.savefig(out/f'{direction}_peak.png',dpi=150); plt.close(fig)
    summary={'input_sha256':hashes,'metrics':metrics,'bin_metrics':bin_rows,'changes':changes,
        'notes':[
            'Read-only analysis of existing full-metric psi/dose runs; no dose formula or inputs changed.',
            'Solver point values are reconstructed piecewise linearly; exact integrals of that reconstruction are used for all windows and bin averages. No extrapolation.',
            'FLUKA 0.01 cm bin averages are converted by 1000*rho (water rho=1); 0.08 cm averages aggregate eight original bins.',
            'Common comparison domain [0.08,40] cm avoids missing solver entrance states. Fixed peak window [30,35], plateau [0.5,6] cm.',
            'Subcell rebinning cannot recover unresolved structure on coarse solver grids; 0.08 cm bins provide a common width no smaller than any solver depth step.',
            'FWHM and distal width use native linear crossing interpolation; no depth alignment.',
            'primary_T_residual is continuous minus stopping, not an independently tallied straggling operator. Secondary material is not split into its operators in saved outputs.',
            'Source energy is a separate diagnostic, excluded from total and component sums. No full energy closure is claimed.']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Water230 peak refinement audit','',*summary['notes'],'',
           '| Direction | Nx | Ng | Angle | Peak | Plateau mean | Area 30-35 | FWHM (mm) |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        if r['component']=='total':
            lines.append(f"| {r['direction']} | {r['nx']} | {r['ng']} | {r['angle']} | {r['peak']:.8f} | {r['plateau_mean_0p5_6']:.8f} | {r['peak_area_30_35']:.8f} | {r['fwhm_mm']:.6f} |")
    lines+=['','Artifacts: peak_refinement.pdf, peak_metrics.csv, bin_metrics.csv, components.csv, coarse_fine_changes.csv, summary.json.',
            '', 'Reproduce: `verification/figure9/venv/bin/python verification/figure9/analyze_water230_peak_refinement.py`']
    lines += ['', '## Coarse-to-fine total changes', '',
              '| Direction | Peak change (%) | Plateau mean change (%) | Peak-window area change (%) | FWHM change (%) | Stopping share of fixed-position peak increment (%) |',
              '|---|---:|---:|---:|---:|---:|']
    for direction in groups:
        rows = [r for r in metrics if r['direction']==direction and r['component']=='total']
        a,b = rows[0],rows[-1]
        delta = [100*(b[k]/a[k]-1) for k in ('peak','plateau_mean_0p5_6','peak_area_30_35','fwhm_mm')]
        dc = {r['component']:r for r in changes if r['direction']==direction}
        share = 100*dc['primary_stopping']['delta_at_fixed_peak_depth']/dc['total']['delta_at_fixed_peak_depth']
        lines.append('| '+direction+' | '+' | '.join(f'{v:.6f}' for v in [*delta,share])+' |')
    lines += ['', '## Interpretation', '',
              'All sequences have essentially unchanged raw plateau dose, rising peaks and decreasing FWHM. The integrals here are reconstructed from post-Strang endpoint diagnostic curves, not accumulated CN-stage energy removal. Their increase alone cannot establish added deposited energy.',
              'The subsequent ../discrete_energy_ledger/ audit measures the actual CN substeps: for depth Nx1000->2000, material-removal area over 30-35 cm changes only 50.83424988->50.83467129 MeV, while whole-domain material removal is nearly invariant. That stage ledger supersedes an interpretation of endpoint-curve area growth as increased CN energy deposition.',
              'At the finest total-peak position, primary stopping accounts for about 94-95% of the coarse-to-fine total increment. This identifies the changing score component, not whether its cause is the fluence, stopping table, low-energy treatment or operator discretization.',
              'Matching 0.01 cm and 0.08 cm depth bins preserves the increasing normalized MAE trend. Binning alone does not explain the discrepancy. Coarse-grid subcell averaging remains reconstruction dependent.',
              'Peak-normalization denominator effects are independently documented in ../normalization_energy_audit/normalization_change_decomposition.csv. Those effects explain the plateau trend, not the absolute dose discrepancy.',
              'A next discriminating diagnostic is the energy-resolved primary stopping contribution at matched peak depths, including low-energy boundary flux separately. Existing depth-integrated coefficient moments cannot reconstruct that weighted local score.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    main()
