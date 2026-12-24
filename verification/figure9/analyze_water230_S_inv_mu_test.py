"""Compare fixed-score IDDs after adding one 1/mu factor to S propagation."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_dose_formula_matrix import COMPONENTS, refs, errors
from analyze_water_dst import normalized
from run_low_energy_stopping_audit import digest, write

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'water230_S_inv_mu_test'
BASE = ROOT/'eq112_113_weak_reference_secondary/water230_pcg_psi_order'


def main():
    fx, references, ref_hash = refs('water230')
    rows, curves, hashes = [], {}, {}
    for angle in (11,21):
        for variant, folder in [('baseline', BASE/f'angle{angle}/fluka_S'),
                                ('extra_S_inv_mu', OUT/f'angle{angle}')]:
            status = json.loads((folder/'status.json').read_text())
            assert status['complete']
            if variant != 'baseline':
                assert status['valid']
                for name, sha in status['outputs_sha256'].items():
                    assert digest(folder/name) == sha
            p = folder/'dose_components_audit.csv'
            hashes[str(p)] = digest(p)
            d = np.genfromtxt(p, delimiter=',', names=True)
            assert len(d) == 2000
            x = d['depth_cm']
            for comp, (field, label) in COMPONENTS.items():
                y = d[field]
                assert np.isfinite(y).all() and np.max(abs(y)) < 1e6
                f = references[comp]
                mae, rmse = errors(100*normalized(y), 100*np.interp(x,fx,normalized(f)))
                raw_mae, raw_rmse = errors(y, np.interp(x,fx,f))
                r = dict(variant=variant, angle=angle, component=comp, mae_pp=mae, rmse_pp=rmse,
                    raw_peak_MeV_per_cm=float(y.max()), peak_depth_cm=float(x[y.argmax()]),
                    raw_mae_MeV_per_cm=raw_mae, raw_rmse_MeV_per_cm=raw_rmse,
                    signed_integral_MeV=float(np.trapezoid(y,x)), negative_nodes=int((y<0).sum()))
                rows.append(r)
                curves[variant,angle,comp] = (x,y)
    with (OUT/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    self_rows = []
    for variant in ('baseline', 'extra_S_inv_mu'):
        for comp in COMPONENTS:
            x11,y11 = curves[variant,11,comp]
            x21,y21 = curves[variant,21,comp]
            np.testing.assert_array_equal(x11,x21)
            mae,rmse = errors(100*normalized(y11),100*normalized(y21))
            self_rows.append(dict(variant=variant,component=comp,self_mae_pp=mae,self_rmse_pp=rmse))
    with (OUT/'grid_self_difference.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=self_rows[0]);writer.writeheader();writer.writerows(self_rows)
    curve_columns,curve_headers=[x11],['depth_cm']
    for comp in COMPONENTS:
        curve_columns += [np.interp(x11,fx,references[comp]),np.interp(x11,fx,normalized(references[comp]))]
        curve_headers += [comp+'_FLUKA_raw',comp+'_FLUKA_normalized']
        for variant in ('baseline','extra_S_inv_mu'):
            for angle in (11,21):
                _,y=curves[variant,angle,comp]
                curve_columns += [y,normalized(y)]
                curve_headers += [f'{comp}_{variant}_{angle}_raw',f'{comp}_{variant}_{angle}_normalized']
    np.savetxt(OUT/'idd_curves.csv',np.column_stack(curve_columns),delimiter=',',
               header=','.join(curve_headers),comments='')
    with PdfPages(OUT/'idd_comparison.pdf') as pdf:
        for raw in (False,True):
            fig, axes = plt.subplots(2,2,figsize=(13,9),layout='constrained')
            fig.suptitle('Water230 | extra 1/mu on S propagation | fixed baseline dose score' +
                         (' | raw dose' if raw else ' | independent peak normalization'))
            for ax, comp in zip(axes.flat,COMPONENTS):
                ref = references[comp]
                ax.plot(fx, ref if raw else normalized(ref),'k--',lw=1.3,label='FLUKA')
                for angle,color in [(11,'#007f86'),(21,'#ca541c')]:
                    for variant,style in [('baseline',':'),('extra_S_inv_mu','-')]:
                        x,y=curves[variant,angle,comp]
                        ax.plot(x,y if raw else normalized(y),style,color=color,
                                label=f'{angle}x{angle} '+variant)
                ax.set(xlim=(0,40),xlabel='Depth (cm)',ylabel='MeV/cm/incident primary' if raw else 'Peak-normalized IDD',title=comp)
                ax.grid(alpha=.2);ax.legend(fontsize=7)
            pdf.savefig(fig)
            if not raw:fig.savefig(OUT/'idd_comparison.png',dpi=150)
            plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for ax,key in zip(axes,('mae_pp','rmse_pp')):
            for comp,color in [('primary_continuous','#007f86'),('total_eq108_109','#ca541c')]:
                for variant,style in [('baseline',':'),('extra_S_inv_mu','-')]:
                    v=[next(r[key] for r in rows if r['angle']==a and r['variant']==variant and r['component']==comp) for a in (11,21)]
                    ax.plot([11,21],v,style+'o',color=color,label=comp+' '+variant)
            ax.set(xticks=[11,21],xlabel='Angular nodes per axis',ylabel=key+' (pp)');ax.grid(alpha=.2);ax.legend(fontsize=7)
        pdf.savefig(fig);plt.close(fig)
    lines=['# Water230：S 额外乘一次 1/μ 的隔离试验','',
        '完整 primary+secondary、横向输运，Nx=2000、Ng=500、Ny=Nz=14，角度11×11/21×21，0–40 cm。',
        '在实际 strict/coalesced 能量推进中，只将 S 的总几何因子由 √q 改为 q；primary 和 secondary 均应用。T、loss、source 和全部 dose 计分沿用基线。',
        '这是固定计分的状态敏感性试验：没有把额外 S 因子同步加入剂量公式，不能将其解释为修改后模型的一致能量沉积验证。',
        '两档运行均补上已独立验证的 PCG 共享内存同步；开关关闭的11/21短程基线回归及轴向primary恒等对照通过。','',
        '| 分量 | 角网格 | 基线 MAE / RMSE pp | S额外1/μ MAE / RMSE pp | 基线峰 / 试验峰 MeV/cm |','|---|---:|---:|---:|---:|']
    for comp in COMPONENTS:
        for a in (11,21):
            b,n=[next(r for r in rows if r['angle']==a and r['variant']==v and r['component']==comp) for v in ('baseline','extra_S_inv_mu')]
            lines.append(f"| {comp} | {a}×{a} | {b['mae_pp']:.6f} / {b['rmse_pp']:.6f} | {n['mae_pp']:.6f} / {n['rmse_pp']:.6f} | {b['raw_peak_MeV_per_cm']:.6f} / {n['raw_peak_MeV_per_cm']:.6f} |")
    lines += ['', '结论：额外因子降低了两档continuous primary相对各自基线的误差，但11→21仍从0.341349/0.510718上升到1.087999/1.215098 pp；Total同样从0.671872/1.080244上升到0.988391/1.420765 pp。未解决加密后参考误差不下降的问题。',
        '', 'MAE/RMSE：截负、各曲线独立原生峰归一、FLUKA先归一再插值到同一2000深度点；单位百分点pp，无深度平移。原始绝对剂量误差、积分和负值点数见 metrics.csv。',
        '', '前一次改到未使用备用内核的尝试保留在 ../water230_S_inv_mu_test_inactive_kernel_attempt/，不纳入系数效果结论。该尝试11网格发生PCG breakdown；不能归因于S额外因子。',
        '', '文件：idd_comparison.pdf、idd_comparison.png、metrics.csv、summary.json、source.patch，各组run_manifest/status保留源码、二进制与输入/输出哈希。',
        '', '复现：`verification/figure9/venv/bin/python verification/figure9/run_water230_S_inv_mu_test.py`','']
    (OUT/'README.md').write_text('\n'.join(lines))
    write(OUT/'summary.json',dict(complete=True,metrics=rows,grid_self_difference=self_rows,reference_sha256=ref_hash,
        dose_sha256=hashes,scope='Fixed baseline scoring; extra S factor affects propagation only.',
        validations=json.loads((OUT/'validation.json').read_text())))
    print(json.dumps(rows,indent=2),flush=True)


if __name__=='__main__':main()
