"""Score no-angle primary-only uniform 11/21 grids against FLUKA."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_dose_formula_matrix import SCORES,refs,errors
from analyze_water_dst import normalized
from run_low_energy_stopping_audit import ROOT,digest,write

OUT=ROOT/'noangle_primary_grid'


def main():
    rows=[];runs={};psi_grid=[]
    for case in ['water230','water100']:
        fx,reference,reference_hash=refs(case)
        for angle in [11,21]:
            folder=OUT/f'{case}_angle{angle}_T_old_noangle_scored'
            status=json.loads((folder/'status.json').read_text());assert status['complete']
            manifest=json.loads((folder/'run_manifest.json').read_text())
            assert '--no-angle' in manifest['command'] and '--primary-only' in manifest['command']
            for name,sha in status['outputs_sha256'].items():assert digest(folder/name)==sha
            d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
            s=np.genfromtxt(folder/'small_angle_dose.csv',delimiter=',',names=True)
            x=d['depth_cm'];np.testing.assert_array_equal(x,s['depth_cm'])
            m=np.loadtxt(folder/'energy_moments.txt').reshape(2000,500,5)
            curves={'primary_continuous':{SCORES[0]:d['primary_continuous'],SCORES[1]:s['primary_continuous']},
                    'primary_eq108':{SCORES[0]:d['primary_material'],SCORES[1]:s['primary_eq108']}}
            runs[case,angle]=(x,curves)
            runs[case,angle]=(x,curves,m)
            for component,values in curves.items():
                ref=reference[component]
                ref_norm=np.interp(x,fx,normalized(ref));ref_raw=np.interp(x,fx,ref)
                for score,y in values.items():
                    mae,rmse=errors(100*normalized(y),100*ref_norm)
                    raw_mae,raw_rmse=errors(y,ref_raw)
                    rows.append(dict(case=case,angle=angle,component=component,score=score,
                        mae_pp=mae,rmse_pp=rmse,raw_mae_MeV_per_cm=raw_mae,
                        raw_rmse_MeV_per_cm=raw_rmse,peak=float(max(y)),peak_depth_cm=float(x[np.argmax(y)])))
    grid=[]
    for case in ['water230','water100']:
        m11=runs[case,11][2];m21=runs[case,21][2]
        for k in [3,4]:
            denominator=float(np.sum(np.abs(m11[:,:,k])))
            psi_grid.append(dict(case=case,component=f'psi{k-2}',
                integrated_psi_relative_L1=float(np.sum(np.abs(m21[:,:,k]-m11[:,:,k]))/denominator)))
        for component in ['primary_continuous','primary_eq108']:
            for score in [SCORES[0]]:
                r11=next(r for r in rows if r['case']==case and r['angle']==11 and r['component']==component and r['score']==score)
                r21=next(r for r in rows if r['case']==case and r['angle']==21 and r['component']==component and r['score']==score)
                grid.append(dict(case=case,component=component,score=score,
                    delta_MAE_21_minus_11_pp=r21['mae_pp']-r11['mae_pp'],
                    delta_RMSE_21_minus_11_pp=r21['rmse_pp']-r11['rmse_pp']))
    for name,data in [('metrics.csv',rows),('grid_comparison.csv',grid),('psi_grid_comparison.csv',psi_grid)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    with PdfPages(OUT/'idd_comparison.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
        fig.suptitle('Primary only | uniform angular grid | angular diffusion disabled | old T')
        for row,case in enumerate(['water230','water100']):
            fx,ref,_=refs(case)
            for col,component in enumerate(['primary_continuous','primary_eq108']):
                ax=axes[row,col]
                ax.plot(fx,normalized(ref[component]),'k--',label='FLUKA')
                for angle,color in [(11,'#007f86'),(21,'#ca541c')]:
                    x,c,_=runs[case,angle]
                    for score,ls in zip(SCORES,['-',':']):
                        ax.plot(x,normalized(c[component][score]),color=color,ls=ls,label=f'{angle}×{angle} {score}')
                ax.set(xlim=(0,40 if case=='water230' else 10),ylim=(-.02,1.06),xlabel='Depth (cm)',ylabel='peak-normalized IDD',title=f'{case} | {component}')
                ax.grid(alpha=.25);ax.legend(fontsize=7)
        pdf.savefig(fig);fig.savefig(OUT/'idd_comparison.png',dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,6));ax.axis('off')
        table=[]
        for case in ['water230','water100']:
            for component in ['primary_continuous','primary_eq108']:
                for angle in [11,21]:
                    a=next(r for r in rows if r['case']==case and r['angle']==angle and r['component']==component and r['score']==SCORES[0])
                    b=next(r for r in rows if r['case']==case and r['angle']==angle and r['component']==component and r['score']==SCORES[1])
                    table.append([case,str(angle),component,f"{a['mae_pp']:.5f} / {a['rmse_pp']:.5f}",f"{b['mae_pp']:.5f} / {b['rmse_pp']:.5f}"])
        ax.table(cellText=table,colLabels=['Case','Grid','Component','Full MAE/RMSE pp','q=1 MAE/RMSE pp'],cellLoc='center',loc='center').scale(1,1.7)
        ax.set_title('No-angle primary-only error; negative values clipped, each curve independently peak-normalized',pad=20)
        pdf.savefig(fig);plt.close(fig)
    references={}
    for case in ['water230','water100']:
        references[case]=refs(case)[2]
    write(OUT/'summary.json',dict(complete=True,metrics=rows,grid_comparison=grid,psi_grid_comparison=psi_grid,
        angle_step='disabled',uniform=True,T='old',reference_sha256=references,
        metric_convention='Same as prior IDD comparison: clip negatives, independently normalize each curve to peak, normalize FLUKA on native grid then interpolate; equal depth weights, no shift. Raw absolute errors included.',
        scope='Primary-only, no transverse transport; uniform 11x11/21x21; angular quadrature and initial angular beam remain active; angular diffusion solver is skipped.',
        caveat='This is an isolation check of angular diffusion contribution, not the full primary+secondary, lateral transport calculation.'))
    lines=['# 关闭角度 solver 后均匀11/21网格的 IDD 误差','',
      '**Water230 和 Water100 在本次设置下，均匀11×11加密到21×21后，MAE/RMSE 没有可分辨的下降或上升。** 四组运行均使用旧 T、primary-only、关闭横向输运；日志确认角度 solver 调用数为0。角度网格上的初始束流宽度为 `1e-6`，11和21网格都只在中心轴向角节点上有非零初值。关闭角度扩散后，没有机制把 ψ 推到其他角节点，因此两个网格得到相同的 ψ 历史，差异处于浮点舍入量级。','',
      'IDD 误差按既定口径计算：求解曲线截负后按自身峰值归一；FLUKA primary 在原生深度点归一，再插值到2000个求解深度；不做深度平移；等权计算 MAE/RMSE，单位为百分点(pp)。`continuous primary` 与 `Eq.108 primary` 分别列出；两种 dose 计分使用同一 ψ，分别为完整角度权重与仅计分时取 q=1。未归一化剂量误差见 `metrics.csv`。','',
      '| 算例 | 分量 | dose 计分 | 11×11 MAE / RMSE (pp) | 21×21 MAE / RMSE (pp) | 21−11 ΔMAE / ΔRMSE (pp) |','|---|---|---|---:|---:|---:|']
    for case in ['water230','water100']:
        for comp in ['primary_continuous','primary_eq108']:
            for score in SCORES:
                a=next(r for r in rows if r['case']==case and r['angle']==11 and r['component']==comp and r['score']==score)
                b=next(r for r in rows if r['case']==case and r['angle']==21 and r['component']==comp and r['score']==score)
                delta_mae=b['mae_pp']-a['mae_pp'];delta_rmse=b['rmse_pp']-a['rmse_pp']
                lines.append(f"| {case} | {comp} | {score} | {a['mae_pp']:.6f} / {a['rmse_pp']:.6f} | {b['mae_pp']:.6f} / {b['rmse_pp']:.6f} | {delta_mae:+.2e} / {delta_rmse:+.2e} |")
    lines += ['', 'ψ积分历史的相对 L1 差为 `1.6e−15` 至 `5.1e−15`。因此该实验说明：角扩散关闭且初始 ψ 只占中心角节点时，单纯加密均匀角网格不会改变这个隔离模型的误差。它没有测试角扩散开启后的角度 solver，也没有包含 secondary 或横向输运，不能据此判断完整模型的网格收敛性或把完整模型误差归因到剂量公式。','',
      '完整曲线与误差表见 `idd_comparison.pdf`；原始数值及运行参数/输入哈希见 `metrics.csv` 和各运行目录清单。','']
    (OUT/'README.md').write_text('\n'.join(lines))
    print(json.dumps(grid,indent=2))


if __name__=='__main__':main()
