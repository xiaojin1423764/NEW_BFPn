"""Attribute the angular-grid change in the archived Water230 IDD peak."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'results'
CURRENT = RUNS / 'water230-joint-grid-dose-20261216'
OUT = CURRENT / 'analysis'
FOLDERS = (RUNS / 'water230-joint-source-20261215' / 'full', CURRENT / 'angle21' / 'full')
ISO = ROOT / 'water230_angle_peak_mechanism'


def read(path):
    return np.genfromtxt(path, delimiter=',', names=True, encoding='utf-8', dtype=None)


def spectrum_score(spectrum, faces, cutoff=15.):
    lo, hi = spectrum['E_lo'], spectrum['E_hi']
    h, mid = hi-lo, (hi+lo)/2
    n, u = spectrum['number_current'], spectrum['energy_current']
    z = u-mid*n
    a, b = n/h, 6*z/(h*h)
    sm, sd = (faces[1:]+faces[:-1])/2, np.diff(faces)/2
    group_score = sm*n + 2*sd*z/h
    # Stopping part of the DG functional, re-evaluated on the same J-weighted
    # spectrum with just the explicit path multiplier replaced by 1.
    cut = faces[0]*lo[0]*(a[0]-b[0])
    trace = a-b
    flow = faces[:-1]*trace
    upper = np.r_[flow[1:], 0.]
    rhs0 = (upper-flow)/h
    rhs1 = 3*(upper+flow-2*sm*a)/h - 2*sd*b/h
    dg = -np.sum(mid*h*rhs0 + h*h/6*rhs1)
    np.testing.assert_allclose(dg, group_score.sum()+cut, atol=2e-12)
    e1, number = u.sum(), n.sum()
    e2 = ((mid*mid+h*h/12)*n+2*mid*z).sum()
    x = np.clip(2*(cutoff-mid)/h, -1, 1)
    low = h/2*(sm*a*(x+1) + (a*sd+b*sm)/2*(x*x-1) + b*sd/3*(x*x*x+1))
    return dict(number=float(number), mean_E_MeV=float(e1/number),
                energy_std_MeV=float(np.sqrt(e2/number-(e1/number)**2)),
                mean_stopping_no_path=float(group_score.sum()/number),
                stopping_no_path=float(group_score.sum()), cutoff_no_path=float(cut),
                stopping_no_path_below_15=float(low.sum())), group_score


def main():
    c = read(OUT/'dose_curves.csv')
    d = [read(f/'dose_components_audit.csv') for f in FOLDERS]
    sec = [read(f/'secondary_score_partition.csv') for f in FOLDERS]
    sp = [read(f/'primary_crossing_spectrum.csv') for f in FOLDERS]
    faces = [read(f/'stopping_faces_audit.csv')['primary_stopping_MeV_per_cm'] for f in FOLDERS]
    np.testing.assert_array_equal(*faces)
    np.testing.assert_array_equal(d[0]['depth_cm'], d[1]['depth_cm'])
    np.testing.assert_allclose(c['depth_center_cm']+.01, d[0]['depth_cm'], atol=2e-12)
    for j, n in enumerate((11, 21)):
        np.testing.assert_allclose(c[f'angle{n}_primary_continuous'], d[j]['primary_continuous'], atol=2e-12)
        np.testing.assert_allclose(c[f'angle{n}_secondary_continuous'], sec[j]['secondary_continuous'], atol=2e-12)

    def score(i):
        st = [float(r['primary_stopping'][i]) for r in d]
        return dict(step_depth_cm=float(d[0]['depth_cm'][i]), bin_center_cm=float(c['depth_center_cm'][i]),
                    total=[float(c[f'angle{n}_hybrid_total'][i]) for n in (11,21)], stopping=st,
                    straggling_score=[float(r['primary_continuous'][i]-s) for r,s in zip(d,st)],
                    secondary_continuous=[float(r['secondary_continuous'][i]) for r in sec])

    def difference(pair):
        return float(pair[1]-pair[0])

    peaks = [int(c[f'angle{n}_hybrid_total'].argmax()) for n in (11,21)]
    assert peaks[0] == peaks[1]
    peak = score(peaks[1])
    peak['delta'] = {k:difference(peak[k]) for k in ('total','stopping','straggling_score','secondary_continuous')}
    np.testing.assert_allclose(sum(peak['delta'][k] for k in ('stopping','straggling_score','secondary_continuous')),
                               peak['delta']['total'], atol=2e-12)
    snapshots = []
    depths = np.unique(sp[0]['depth_cm'])
    np.testing.assert_array_equal(depths, np.unique(sp[1]['depth_cm']))
    near = depths[np.argmin(abs(depths-peak['step_depth_cm']))]
    spectra = []
    for x in depths:
        i = int(np.argmin(abs(d[0]['depth_cm']-x)))
        assert abs(d[0]['depth_cm'][i]-x)<1e-10
        row = score(i)
        parts = []
        for j in range(2):
            data = sp[j][sp[j]['depth_cm']==x]
            np.testing.assert_array_equal(data['group'], np.arange(len(faces[j])-1))
            part, per_group = spectrum_score(data, faces[j])
            part['explicit_path_in_score'] = row['stopping'][j]-part['stopping_no_path']-part['cutoff_no_path']
            if x == near:
                spectra.append((data,per_group))
            parts.append(part)
        a,b = parts
        # Exact symmetric split of (N*meanS)_21 - (N*meanS)_11.
        number = (b['number']-a['number'])*(a['mean_stopping_no_path']+b['mean_stopping_no_path'])/2
        spectrum = (b['mean_stopping_no_path']-a['mean_stopping_no_path'])*(a['number']+b['number'])/2
        items = dict(number=float(number), normalized_spectrum=float(spectrum),
                     cutoff_no_path=difference([p['cutoff_no_path'] for p in parts]),
                     explicit_path_in_score=difference([p['explicit_path_in_score'] for p in parts]),
                     straggling_score=difference(row['straggling_score']),
                     secondary_continuous=difference(row['secondary_continuous']))
        np.testing.assert_allclose(sum(items.values()),difference(row['total']),atol=2e-12)
        snapshots.append(dict(**row, angle11=a, angle21=b, contributions=items))
    snapshot = next(r for r in snapshots if r['step_depth_cm']==near)
    angular = read(ISO/'isolated_angle_moments.csv')[:2]
    isolation = {k:angular[k].tolist() for k in ('mean_r2','mean_r4','excess_path_mean_cm','excess_path_std_cm')}
    (OUT/'angle_grid_peak_attribution.json').write_text(json.dumps(dict(peak=peak, closest_snapshot=snapshot,
        snapshots=snapshots, fixed_230MeV_32cm_isolation_11_and_21=isolation),indent=2)+'\n')
    plot(spectra,snapshot,OUT/'angle_grid_peak_attribution.pdf')
    print(json.dumps(dict(peak=peak, closest_snapshot=snapshot, isolation=isolation),indent=2))


def plot(spectra, row, path):
    import matplotlib.pyplot as plt

    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.2,4.6),layout='constrained')
    for n,(data,per_group) in zip((11,21),spectra):
        lo, hi = data['E_lo'],data['E_hi']
        ax.stairs(per_group/(hi-lo),np.r_[lo,hi[-1]],label=f'{n}×{n}')
    ax.set(xlim=(1,55),xlabel='Primary proton energy (MeV)',ylabel='Stopping score per MeV of proton energy\n(excludes cutoff and explicit path factor)',
           title=f"Scoring spectrum, depth bin {row['bin_center_cm']:.2f} cm")
    ax.axvline(15,ls=':',color='0.35',linewidth=.8)
    ax.legend()
    names = ['Primary count','Normalized energy spectrum','Residual at energy cutoff','Explicit path factor in score','Straggling score','Secondary continuous']
    values = list(row['contributions'].values())
    y = np.arange(len(names))
    bx.barh(y,values,color=['#255b83' if v>=0 else '#b46d43' for v in values]); bx.axvline(0,color='0.5',linewidth=.8)
    bx.set_yticks(y,names); bx.invert_yaxis()
    bx.set(xlabel='Change (MeV/cm per incident proton)',title='21×21 minus 11×11')
    for p in (ax,bx):
        p.grid(axis='x',alpha=.2)
    fig.savefig(path); plt.close(fig)


if __name__=='__main__':
    main()
