#!/usr/bin/env python3
"""Compare isolated Water230 primary elastic transport runs to matched FLUKA scores."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np

from analyze_water230_sigma101_primary_refinement import (OUT as CROSSING, INTERVALS,
    number_ledger, same_primary_inputs)
from analyze_water230_joint_peak_attribution import spectrum_score
from audit_water230_joint_elastic_baseline import ARCHIVE, sha
from compare_water230_joint_grid_dose import fluka

DX = .02
GRIDS = (11, 21)
MODES = ('energy', 'joint')
DEPTHS = (6., 20., 28., 32.56, 33.20)
LABELS = dict(energy='New elastic, energy only', joint='New elastic, energy + angle',
              old='Original removal rate', old_jump='Measured 101, previous elastic jump')
COLORS = {11:'#b05428', 21:'#007565'}


def read(p):
    return np.genfromtxt(p, names=True, delimiter=',', ndmin=1)


def errors(d):
    return dict(mae=float(np.mean(abs(d))), rmse=float(np.sqrt(np.mean(d*d))))


def curve_errors(x, y, ref):
    vals = dict(absolute=y-ref, own_peak_pp=100*(y/max(y)-ref/max(ref)))
    return {name:dict(global_=errors(v), plateau_0_to_6_cm=errors(v[x<6])) for name,v in vals.items()}


def shape(x, y):
    i = int(np.argmax(y))
    peak = y[i]
    def crossing(level, proximal=False):
        a,b = (y[:-1]<level,y[1:]>=level) if proximal else (y[:-1]>=level,y[1:]<level)
        roots = np.flatnonzero(a&b)
        roots = roots[roots<i] if proximal else roots[roots>=i]
        assert roots.size, (level, proximal)
        j = roots[-1] if proximal else roots[0]
        return float(x[j]+(level-y[j])/(y[j+1]-y[j])*(x[j+1]-x[j]))
    return dict(peak=float(peak), peak_depth_cm=float(x[i]), R80_cm=crossing(.8*peak),
                FWHM_cm=crossing(.5*peak)-crossing(.5*peak, True), integral_MeV=float(DX*y.sum()))


def load(folder, steps, reference, x):
    meta = json.loads((folder/'run_manifest.json').read_text())
    status = json.loads((folder/'status.json').read_text())
    assert status['complete'] and meta['steps']==steps
    same_primary_inputs(folder)
    assert meta['parent_manifest_sha256']==sha(ARCHIVE/'angle21/full/run_manifest.json')
    assert '--primary-dose-exclude-loss' in meta['command'] and '--primary-only' in meta['command']
    d = np.loadtxt(folder/'idd_output.txt', ndmin=2)
    np.testing.assert_allclose(d[:,0]-.5*DX, x[:steps], rtol=0, atol=5e-12)
    spec = read(folder/'primary_crossing_spectrum.csv') if steps>=300 else None
    p = read(folder/'primary_paired_elastic_ledger.csv')
    cols = ('cut_number','backward_number','angular_boundary_number','recoil_energy','cut_energy',
            'backward_energy','angular_boundary_energy')
    assert len(p)==4*steps
    np.testing.assert_array_equal(p['call'], np.arange(4*steps))
    if meta['mode']=='energy':
        np.testing.assert_array_equal(p['backward_number'],0)
        np.testing.assert_allclose(p['angular_boundary_number'],0,atol=2e-14,rtol=0)
    nledger = number_ledger(folder,steps,spec)
    for a,b in (*INTERVALS,(0.,steps*DX)):
        if round(b/DX)>steps:
            continue
        part = p[round(a/DX)*4:round(b/DX)*4]
        event = {k:float(part[k].sum()) for k in cols}
        row = nledger[f'{a:g}-{b:g}']
        np.testing.assert_allclose(sum(event[k] for k in cols[:3]),row['elastic_jump'],atol=2e-10,rtol=0)
        row.update(event)
    rows = {}
    if spec is not None:
        table = read(folder/'stopping_faces_audit.csv')
        for depth in DEPTHS:
            if round(depth/DX)>steps:
                continue
            s = spec[abs(spec['depth_cm']-depth)<1e-8]
            assert len(s)==500, (depth,len(s))
            np.testing.assert_array_equal(s['E_lo'],table['energy_MeV'][:-1])
            np.testing.assert_array_equal(s['E_hi'],table['energy_MeV'][1:])
            m,_ = spectrum_score(s,table['primary_stopping_MeV_per_cm'])
            f = reference[depth]['FLUKA']
            m['number_delta'] = m['number']-f['number']
            m['number_term'] = m['number_delta']*(m['mean_stopping_no_path']+f['mean_stopping_no_path'])/2
            m['spectrum_term'] = (m['mean_stopping_no_path']-f['mean_stopping_no_path'])*(m['number']+f['number'])/2
            np.testing.assert_allclose(m['number_term']+m['spectrum_term'],m['stopping_no_path']-f['stopping_no_path'],atol=5e-12)
            rows[depth] = m
    return d[:,1], dict(crossings=rows, ledgers=nledger, status=status, kernel=meta['kernel'],
                        manifest_sha256=sha(folder/'run_manifest.json'), idd_sha256=sha(folder/'idd_output.txt'))


def make_plot(path, x, ref, curves, data):
    with PdfPages(path) as pdf:
        for n in GRIDS:
            fig, axes = plt.subplots(2,2,figsize=(11.7,8.25), layout='constrained')
            fig.suptitle(f'Water230: primary continuous score | {n}×{n}')
            for i, row in enumerate(axes):
                norm = lambda y: y/y.max() if i else y
                for j,ax in enumerate(row):
                    ax.plot(x,norm(ref),color='k',label='FLUKA BEAMPART (3 seeds)')
                    for mode, color, ls in [('old','.55',':'),('old_jump','.45','--'),('energy','#b05428','-'),('joint','#007565','-')]:
                        if (n,mode) not in curves:
                            continue
                        ax.plot(x,norm(curves[n,mode]),color=color,ls=ls,label=LABELS[mode])
                    ax.set(xlim=(30,35) if j else (0,40),xlabel='Depth bin center (cm)')
                    ax.grid(alpha=.25)
                    if i: ax.yaxis.set_major_formatter(PercentFormatter(1))
                row[0].set_ylabel('Each curve / its own peak' if i else 'MeV/cm per incident proton')
            axes[0,0].legend(fontsize=8)
            pdf.savefig(fig);plt.close(fig)
        if not data:
            return
        fig,(a,b)=plt.subplots(1,2,figsize=(11.7,5.0),layout='constrained')
        for (n,mode), m in data.items():
            label=f'{n}×{n} {mode}'
            style=dict(color=COLORS[n],ls='-' if mode=='joint' else '--',label=label)
            a.plot(x,curves[n,mode]-ref,**style)
            b.plot(list(m['crossings']),[100*r['number_delta'] for r in m['crossings'].values()],marker='o',**style)
        a.set(xlabel='Depth (cm)',ylabel='Primary dose minus FLUKA (MeV/cm per primary)')
        b.set(xlabel='Depth (cm)',ylabel='Forward current minus FLUKA (percentage points)')
        for ax in (a,b):
            ax.axhline(0,color='k',lw=.6);ax.grid(alpha=.25);ax.legend(fontsize=8)
        pdf.savefig(fig);plt.close(fig)


def main(work):
    out=work/'analysis'
    f,fhash=fluka()
    x=f['depth_cm'].mean(axis=0)
    ref=f['beam_primary'].mean(axis=0)
    np.testing.assert_allclose(x,(np.arange(2000)+.5)*DX,atol=2e-12,rtol=0)
    old=json.loads((CROSSING/'primary_crossing_refinement.json').read_text())
    crossing={r['depth_cm']:r for r in old['rows']}
    curves={}; live={}; scores={}; states={}; grid={}
    for n in GRIDS:
        previous=read(ARCHIVE/f'angle{n}/analysis/idd_curves.csv')
        np.testing.assert_allclose(previous['depth_cm'],x,atol=2e-12,rtol=0)
        np.testing.assert_allclose(previous['primary_FLUKA'],ref,atol=2e-12,rtol=0)
        for mode, col in [('old','primary_baseline'),('old_jump','primary_sigma101')]:
            curves[n,mode]=previous[col]
        for mode in MODES:
            case=work/'full'/f'angle{n}-{mode}'
            s=case/'status.json'
            states[n,mode]=json.loads(s.read_text()) if s.exists() else {'status':'queued'}
            if states[n,mode].get('complete'):
                curves[n,mode],live[n,mode]=load(case,2000,crossing,x)
        if all((n,m) in live for m in MODES):
            assert live[n,'energy']['kernel']['input_sha256']==live[n,'joint']['kernel']['input_sha256']
    for key,y in curves.items():
        scores[key]=dict(**shape(x,y), **curve_errors(x,y,ref))
    for m in MODES:
        if all((n,m) in live for n in GRIDS):
            grid[m]=curve_errors(x,curves[21,m],curves[11,m])
    keys=lambda a: {f'{n}x{n}-{m}':v for (n,m),v in a.items()}
    result=dict(FLUKA=dict(**shape(x,ref),reference_SHA256=fhash),
                archived_crossing_table_SHA256=sha(CROSSING/'primary_crossing_refinement.json'),
                FLUKA_crossings={x:crossing[x]['FLUKA'] for x in DEPTHS},
                states=keys(states), scores=keys(scores), completed_transport=keys(live), grid_11_to_21=grid)
    (out/'primary_elastic_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    table={'depth_cm':x,'FLUKA':ref,**keys(curves)}
    np.savetxt(out/'primary_elastic_curves.csv',np.column_stack(list(table.values())),delimiter=',',header=','.join(table),comments='')
    make_plot(out/'primary_elastic_comparison.pdf', x, ref, curves, live)
    lines=['# Water230 初级弹性散射对照','',
           '统一计分：初级连续沉积对 FLUKA BEAMPART。全部误差按 0.02 cm 箱中心比较；平台取 0–6 cm，峰归一化用各自原始曲线的峰值。',
           '这些曲线只包含初级质子连续计分。','',
           '|角网格与条件|峰高|峰深 / R80 / FWHM（cm）|全域绝对 MAE / RMSE|平台绝对 MAE / RMSE|全域归一化 MAE / RMSE（pp）|平台归一化 MAE / RMSE（pp）|',
           '|--|--:|--:|--:|--:|--:|--:|']
    def vals(d,*k): return ' / '.join(f'{d[v]:.5f}' for v in k)
    def es(d,k,p): return vals(d[k][p],'mae','rmse')
    rf=result['FLUKA']
    lines.append(f"|FLUKA|{rf['peak']:.5f}|{vals(rf,'peak_depth_cm','R80_cm','FWHM_cm')}|—|—|—|—|")
    names=dict(old='旧移除率',old_jump='实测 101、旧弹性跳跃',energy='新弹性，仅能量',joint='新弹性，能量与方向')
    for n in GRIDS:
        for m in names:
            s=scores.get((n,m))
            if s is None:
                lines.append(f"|{n}×{n} {names[m]}|{states[n,m]['status']}|—|—|—|—|—|")
                continue
            lines.append('|'+ '|'.join([f'{n}×{n} {names[m]}',f"{s['peak']:.5f}",vals(s,'peak_depth_cm','R80_cm','FWHM_cm'),
                *[es(s,k,p) for k in ('absolute','own_peak_pp') for p in ('global_','plateau_0_to_6_cm')]])+'|')
    for m,s in grid.items():
        lines += ['',f"{names[m]} 11→21 曲线自身差：全域绝对 {es(s,'absolute','global_')}、平台绝对 {es(s,'absolute','plateau_0_to_6_cm')}；"
                  f"各自峰归一化后全域 {es(s,'own_peak_pp','global_')}、平台 {es(s,'own_peak_pp','plateau_0_to_6_cm')} pp。"]
    if live:
        lines += ['', '|角网格与条件|深度（cm）|FLUKA 穿越数 → 模型穿越数|共同停止本领计分：数量差 / 谱形差|', '|--|--:|--:|--:|']
        for (n,m), v in live.items():
            for d,r in v['crossings'].items():
                lines.append(f"|{n}×{n} {names[m]}|{d:.2f}|{crossing[d]['FLUKA']['number']:.6f} → {r['number']:.6f}|{r['number_term']:+.6f} / {r['spectrum_term']:+.6f}|")
        lines += ['', '|角网格与条件|0–40 cm 核非弹性|实际横向外流|角扩散边界|弹性散射出角域|弹性散射转入后向|', '|--|--:|--:|--:|--:|--:|']
        for (n,m),v in live.items():
            l=v['ledgers']['0-40']
            lines.append(f"|{n}×{n} {names[m]}|{l['inelastic']:.6f}|{l['transverse']:.6f}|{l['angle_boundary']:.6f}|{l['angular_boundary_number']:.6f}|{l['backward_number']:.6f}|")
        lines += ['', '以上为每个入射质子的数量；人工角域边界和后向散射单列，只有与几何边界对应的外流才计入实际横向外流。']
    lines += ['', '[对照图](primary_elastic_comparison.pdf) · [曲线 CSV](primary_elastic_curves.csv) · [完整误差、能量及粒子数账](primary_elastic_comparison.json)']
    (out/'primary_elastic_comparison.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    main(p.parse_args().work.resolve())
