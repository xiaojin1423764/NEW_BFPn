#!/usr/bin/env python3
"""Compare angular resolution and the primary removal table in a 2×2 design."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np

from analyze_water230_joint_fluka_residual import read, sha
from compare_water230_joint_grid_dose import SEEDS, fluka, metrics, normalized
from run_water230_primary_sigma101 import WORK, ROOT, base, write

TABLES = ('baseline', 'sigma101')
GRIDS = (11, 21)
COLORS = {11:'#b5572c',21:'#007b69'}
GROUPS = ('primary', 'secondary', 'hybrid_total')
DEPTHS = (32.56,33.20)


def split(a, b):
    """Exact symmetric product split of Δ(N*mean(S))."""
    n = (b['number']-a['number'])*(b['mean_stopping_no_path']+a['mean_stopping_no_path'])/2
    s = (b['mean_stopping_no_path']-a['mean_stopping_no_path'])*(b['number']+a['number'])/2
    d = b['stopping_no_path']-a['stopping_no_path']
    np.testing.assert_allclose(n+s,d,atol=3e-13,rtol=0)
    return dict(common_stopping_proxy=d, number=n, spectrum=s,
                below_15_MeV=b['stopping_no_path_below_15']-a['stopping_no_path_below_15'])


def band_scores(data, faces, edges):
    """Integrate the reconstructed P1 spectrum times the piecewise linear S."""
    lo, hi = data['E_lo'], data['E_hi']
    h, mid = hi-lo, (hi+lo)/2
    n, u = data['number_current'], data['energy_current']
    a, b = n/h, 6*(u-mid*n)/h**2
    sm, sd = (faces[1:]+faces[:-1])/2, np.diff(faces)/2
    t = np.clip(2*(edges[:,None]-mid)/h, -1,1)
    cdf_n = np.sum(h/2*(a*(t+1)+b/2*(t*t-1)), axis=1)
    cdf_s = np.sum(h/2*(sm*a*(t+1)+(a*sd+b*sm)/2*(t*t-1)+b*sd/3*(t*t*t+1)),axis=1)
    return np.diff(cdf_n),np.diff(cdf_s)


def load_fluka_snapshot(hashes):
    c = {}
    for seed in (1231307,2231307):
        src = ROOT/f'primary_history_attribution/n200000_s{seed}/attribution001_PRIMARY_CROSSINGS.csv'
        assert sha(src) == hashes[str(seed)]['crossing_sha256']
        with src.open() as f:
            fields = f.readline().strip().split(',')
            names = ('history','depth_cm','energy_MeV','weight')
            a = np.loadtxt(f,delimiter=',',usecols=[fields.index(n) for n in names],
                           dtype=[(n,'f8') for n in names])
        for depth in DEPTHS:
            b = a[np.abs(a['depth_cm']-depth)<1e-7]
            _,i = np.unique(b['history'],return_index=True)
            b = b[i]
            c.setdefault(depth,[]).append(b[b['energy_MeV']>=1])
    return {d:np.concatenate(cs) for d,cs in c.items()}


def plot(pdf, curves, snapshots):
    x = curves[11]['depth_cm']
    fig, axes = plt.subplots(2,2,figsize=(11.7,8.25),layout='constrained',sharex='col')
    fig.suptitle('Water230 | Angular grid and primary 101 removal rate\n'
                 'Hybrid total: beam and matched secondary model scores + FLUKA complementary dose')
    for row, ordinate in zip(axes, (lambda y:y, normalized)):
        for ax, lim in zip(row, ((0,40),(30,35))):
            ax.plot(x,ordinate(curves[11]['hybrid_total_FLUKA']),c='.2',lw=1.45,label='FLUKA')
            for n in GRIDS:
                for k,ls,label in zip(TABLES,('--','-'),('original','new 101 rate')):
                    ax.plot(x,ordinate(curves[n][f'hybrid_total_{k}']),color=COLORS[n],lw=1.4,ls=ls,label=f'{n}×{n}, {label}')
            if ordinate is normalized:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.set_xlabel('Depth bin center (cm)')
            ax.set(xlim=lim);ax.grid(alpha=.25)
    axes[0,0].set_ylabel('MeV/cm per incident proton')
    axes[1,0].set_ylabel('Percent of each curve’s peak')
    axes[0,0].legend(fontsize=8)
    pdf.savefig(fig);plt.close(fig)

    fig,axes = plt.subplots(2,2,figsize=(11.7,8.25),layout='constrained')
    fig.suptitle('Water230 | Residual after replacing the primary removal table')
    for (ax, kind) in zip(axes[0],('hybrid_total','primary')):
        for n in GRIDS:
            ax.plot(x,curves[n][f'{kind}_sigma101']-curves[n][f'{kind}_FLUKA'],
                    c=COLORS[n],lw=1.45,label=f'{n}×{n}')
        ax.set(xlim=(0,40),xlabel='Depth bin center (cm)',ylabel='MeV/cm per incident proton',
               title='Hybrid total minus FLUKA' if kind=='hybrid_total' else 'Primary score minus FLUKA BEAMPART')
    for ax, d in zip(axes[1],DEPTHS):
        field, label = 'stopping', 'Stopping proxy minus FLUKA by energy'
        a = snapshots[d]; edge = np.array(a['energy_edges'])
        reference = np.asarray(a['spectra']['FLUKA'][field])
        for n in GRIDS:
            r = a['spectra'][str(n)]
            ax.stairs((np.asarray(r[field])-reference)/np.diff(edge),edge,color=COLORS[n],label=f'{n}×{n}')
        ax.axhline(0,color='.4',lw=.8)
        ax.set(xlim=(1,60),xlabel='Primary kinetic energy (MeV)',title=f'{d:g} cm: {label}',
               ylabel='Stopping score difference per MeV')
    for ax in axes.flat:
        ax.grid(alpha=.22);ax.legend(fontsize=8)
    pdf.savefig(fig);plt.close(fig)


def write_readme(path, data, contrasts):
    ref = data[11]['FLUKA_total']
    lines = ['# Water230：初级移除率与角度网格交叉对照', '',
             '40 cm，2000 深度步、500 能群。比较的是混合总沉积：模型初级与匹配次级连续计分，加 FLUKA 互补沉积。', '',
             '| 配置 | 峰高 | 相对 FLUKA | 绝对 MAE / RMSE | 各自峰归一化 MAE / RMSE（百分点） | R80（cm） |',
             '|---|---:|---:|---:|---:|---:|',
             f"| FLUKA | {ref['peak_MeV_per_cm']:.5f} | — | — | — | {ref['R80_cm']:.5f} |"]
    for n in GRIDS:
        for k, label in zip(TABLES,('原率','实测 101 率')):
            a = data[n][k]['hybrid_total']
            b, c = (a[t] for t in ('absolute_MeV_per_cm','each_own_peak_pp'))
            lines.append(f"| {n}×{n} {label} | {a['peak_MeV_per_cm']:.5f} | {a['delta_peak_percent']:+.3f}%"
                         f" | {b['mae']:.5f} / {b['rmse']:.5f} | {c['mae']:.5f} / {c['rmse']:.5f} | {a['R80_cm']:.5f} |")
    peak = contrasts['FLUKA_peak_bin']
    g = peak['hybrid_total']
    lines += ['', '峰高和绝对误差的单位为 MeV/cm/入射质子。', '',
              f"在 FLUKA 的峰箱 {peak['depth_cm']:.2f} cm，11→21 的差在旧率下为 {g['grid_effect_old']:+.5f}，"
              f"在新率下为 {g['grid_effect_new']:+.5f}；同箱的 21×21 换表影响为 {g['table_effect_21']:+.5f}。", '',
              '| 21×21 换表后深度（cm） | 模型初级穿越数 | FLUKA 穿越数 | 共同停止本领计分：数量项 / 能谱项 |',
              '|---:|---:|---:|---:|']
    for r in data[21]['crossings']:
        if r['depth_cm'] in (6.,20.,28.,32.56,33.20):
            a, b = r['sigma101'],r['FLUKA']
            q = a['difference_from_FLUKA']
            lines.append(f"| {r['depth_cm']:.2f} | {a['number']:.6f} | {b['number']:.6f} | "
                         f"{q['number_term']:+.5f} / {q['spectrum_term']:+.5f} |")
    lines += ['', '[对照图](idd_sigma101_angular_grids.pdf) · [数值明细与分能段谱](sigma101_grid_comparison.json)']
    path.write_text('\n'.join(lines)+'\n')


def main():
    curves, data = {}, {}
    out = WORK/'analysis'
    for n in GRIDS:
        folder = WORK/f'angle{n}'/'analysis'
        curves[n] = read(folder/'idd_curves.csv')
        data[n] = json.loads((folder/'idd_metrics.json').read_text())
        assert data[n]['angular_grid'] == [n,n]
    m11, m21 = (json.loads((WORK/f'angle{n}/full/run_manifest.json').read_text()) for n in GRIDS)
    for k in ('event_rate_sha256','binary_sha256','frozen_inputs_sha256','source_sha256'):
        assert m11[k] == m21[k], k
    assert data[11]['FLUKA_reference_sha256']==data[21]['FLUKA_reference_sha256']
    assert data[11]['FLUKA_total']==data[21]['FLUKA_total']
    for c in curves[11].dtype.names:
        if c == 'depth_cm' or c.endswith('_FLUKA'):
            np.testing.assert_array_equal(curves[11][c],curves[21][c])
    x = curves[11]['depth_cm']
    f = curves[11]['hybrid_total_FLUKA']
    fluka_seed_views, hashes = fluka()
    assert hashes == data[11]['FLUKA_reference_sha256']
    dose = fluka_seed_views['total']
    np.testing.assert_allclose(dose.mean(0),f,atol=2e-12,rtol=0)
    variations = {str(seed):metrics(x,dose[j],dose[np.arange(len(dose))!=j].mean(0))
                  for j,seed in enumerate(SEEDS)}
    contrasts = {}
    for label,i in [('FLUKA_peak_bin',int(f.argmax())),
                    ('original_21_peak_bin',int(curves[21]['hybrid_total_baseline'].argmax())),
                    ('corrected_21_peak_bin',int(curves[21]['hybrid_total_sigma101'].argmax()))]:
        a,b = curves.values()
        contrasts[label] = dict(depth_cm=float(x[i]))
        for key in GROUPS:
            go,gn = [float(b[f'{key}_{k}'][i]-a[f'{key}_{k}'][i]) for k in TABLES]
            r11,r21 = [float(c[f'{key}_sigma101'][i]-c[f'{key}_baseline'][i]) for c in (a,b)]
            np.testing.assert_allclose(gn-go,r21-r11,atol=1e-14,rtol=0)
            contrasts[label][key] = dict(grid_effect_old=go,grid_effect_new=gn,
                                         table_effect_11=r11,table_effect_21=r21,interaction=gn-go)
    crossing_differences = []
    for a,b in zip(data[11]['crossings'],data[21]['crossings']):
        assert a['depth_cm']==b['depth_cm'] and a['FLUKA']==b['FLUKA']
        crossing_differences.append(dict(depth_cm=a['depth_cm'],
            old_grid=split(a['baseline'],b['baseline']),new_grid=split(a['sigma101'],b['sigma101']),
            table_11=split(a['baseline'],a['sigma101']),table_21=split(b['baseline'],b['sigma101'])))
    for n in GRIDS:
        state, _ = base(n)
        corrected = WORK/f'angle{n}/full'
        for k, p in [('baseline',state),('sigma101',corrected)]:
            assert sha(p/'primary_crossing_spectrum.csv')==data[n][k]['hashes']['primary_crossing_spectrum.csv']
    s = read(WORK/'angle11/full/stopping_faces_audit.csv')
    np.testing.assert_array_equal(s, read(WORK/'angle21/full/stopping_faces_audit.csv'))
    faces = s['primary_stopping_MeV_per_cm']
    energies = s['energy_MeV']
    energy_edges = np.r_[np.arange(1.,61.),65.,75.,100.,260.]
    crossing_ref = ROOT/'results/water230-joint-grid-dose-20261216/analysis/joint_fluka_primary_residual.json'
    fluka_snapshot = load_fluka_snapshot(json.loads(crossing_ref.read_text())['inputs'])
    snapshots = {}
    model = {n:read(WORK/f'angle{n}/full/primary_crossing_spectrum.csv') for n in GRIDS}
    for depth in DEPTHS:
        r = dict(energy_edges=energy_edges.tolist(),spectra={})
        ref_row = next(a for a in data[11]['crossings'] if a['depth_cm']==depth)['FLUKA']
        e,w = fluka_snapshot[depth]['energy_MeV'],fluka_snapshot[depth]['weight']/400000
        score = w*np.interp(e,energies,faces)
        np.testing.assert_allclose((w.sum(),score.sum()),(ref_row['number'],ref_row['stopping_no_path']),atol=3e-13,rtol=0)
        r['spectra']['FLUKA'] = {k:np.histogram(e,energy_edges,weights=v)[0].tolist()
                                 for k,v in [('number',w),('stopping',score)]}
        for n in GRIDS:
            m = model[n][model[n]['depth_cm']==depth]
            nn,ss = band_scores(m,faces,energy_edges)
            row = next(a for a in data[n]['crossings'] if a['depth_cm']==depth)['sigma101']
            np.testing.assert_allclose((nn.sum(),ss.sum()),(row['number'],row['stopping_no_path']),atol=3e-13,rtol=0)
            r['spectra'][str(n)] = dict(number=nn.tolist(),stopping=ss.tolist())
        bounds = [1.,5.,10.,15.,25.,45.,260.]
        index = np.searchsorted(energy_edges,bounds)
        r['stopping_residual_by_band'] = {}
        for lo,hi,i,j in zip(bounds,bounds[1:],index,index[1:]):
            f = np.sum(r['spectra']['FLUKA']['stopping'][i:j])
            r['stopping_residual_by_band'][f'{lo:g}-{hi:g}'] = {
                str(n):float(np.sum(r['spectra'][str(n)]['stopping'][i:j])-f) for n in GRIDS}
        snapshots[depth]=r
    out.mkdir(exist_ok=True)
    write(out/'sigma101_grid_comparison.json',dict(
        FLUKA=data[11]['FLUKA_total'], FLUKA_each_seed_vs_mean_of_other_seeds=variations,
        runs={str(n):{k:data[n][k]['hybrid_total'] for k in TABLES} for n in GRIDS},
        fixed_bin_contrasts=contrasts, primary_crossing_contrasts=crossing_differences,
        conditional_spectra_files_sha256={'reference_snapshot':sha(crossing_ref),
            **{str(n):sha(WORK/f'angle{n}/full/primary_crossing_spectrum.csv') for n in GRIDS}}, spectra=snapshots))
    with PdfPages(out/'idd_sigma101_angular_grids.pdf') as pdf:
        plot(pdf,curves,snapshots)
    write_readme(out/'summary.md',data,contrasts)


if __name__=='__main__':
    main()
