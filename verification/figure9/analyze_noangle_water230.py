"""Report Water230 no-angle 11/21 results while Water100 runs in background."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_dose_formula_matrix import COMPONENTS, SCORES, errors, refs
from analyze_water_dst import normalized
from run_low_energy_stopping_audit import ROOT, digest, write

OUT = ROOT / 'noangle_grid_dose'
REPORT = OUT / 'water230_partial'


def main():
    case='water230';fx,ref,ref_hash=refs(case);metrics=[];runs={}
    for angle in [11,21]:
        folder=OUT/f'{case}_angle{angle}_T_old_noangle'
        status=json.loads((folder/'status.json').read_text());assert status['complete']
        manifest=json.loads((folder/'run_manifest.json').read_text())
        assert '--no-angle' in manifest['command']
        assert '--primary-only' not in manifest['command'] and '--no-transport' not in manifest['command']
        assert status['angular_solver_calls']==0
        for filename,sha in status['outputs_sha256'].items():assert digest(folder/filename)==sha
        d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        s=np.genfromtxt(folder/'small_angle_dose.csv',delimiter=',',names=True)
        x=d['depth_cm'];np.testing.assert_array_equal(x,s['depth_cm']);assert len(x)==2000
        curves={}
        for component,(field,_) in COMPONENTS.items():
            curves[component]={SCORES[0]:d[field],SCORES[1]:s[component]}
            for score,y in curves[component].items():
                mae,rmse=errors(100*normalized(y),100*np.interp(x,fx,normalized(ref[component])))
                raw_mae,raw_rmse=errors(y,np.interp(x,fx,ref[component]))
                metrics.append(dict(angle=angle,component=component,score=score,mae_pp=mae,rmse_pp=rmse,
                    raw_mae_MeV_per_cm=raw_mae,raw_rmse_MeV_per_cm=raw_rmse,
                    peak=float(np.max(y)),peak_depth_cm=float(x[np.argmax(y)])))
        runs[angle]=(x,curves)
    grid=[]
    for component in COMPONENTS:
        for score in SCORES:
            a=next(r for r in metrics if r['angle']==11 and r['component']==component and r['score']==score)
            b=next(r for r in metrics if r['angle']==21 and r['component']==component and r['score']==score)
            x,y11=runs[11];_,y21=runs[21]
            d_mae,d_rmse=errors(100*normalized(y21[component][score]),100*normalized(y11[component][score]))
            grid.append(dict(component=component,score=score,delta_MAE_21_minus_11_pp=b['mae_pp']-a['mae_pp'],
                delta_RMSE_21_minus_11_pp=b['rmse_pp']-a['rmse_pp'],
                grid_difference_MAE_pp=d_mae,grid_difference_RMSE_pp=d_rmse))
    REPORT.mkdir(exist_ok=True)
    with (REPORT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    with (REPORT/'grid_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(grid[0]));w.writeheader();w.writerows(grid)
    angle_on=[]
    with (ROOT/'dose_formula_matrix_water/metrics.csv').open() as f:
        on=list(csv.DictReader(f))
    for component in ['primary_continuous','total_eq108_109']:
        for enabled,rows in [(True,on),(False,metrics)]:
            vals=[]
            for angle in [11,21]:
                row=next(r for r in rows if int(r['angle'])==angle and r['component']==component and r['score']==SCORES[0])
                vals.append((float(row['mae_pp']),float(row['rmse_pp'])))
            angle_on.append(dict(component=component,angle_step='on' if enabled else 'off',
                mae_11_pp=vals[0][0],rmse_11_pp=vals[0][1],mae_21_pp=vals[1][0],rmse_21_pp=vals[1][1],
                delta_mae_pp=vals[1][0]-vals[0][0],delta_rmse_pp=vals[1][1]-vals[0][1]))
    with (REPORT/'angle_on_off_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(angle_on[0]));w.writeheader();w.writerows(angle_on)
    with PdfPages(REPORT/'idd_comparison.pdf') as pdf:
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        fig.suptitle('Water230 | uniform angular grids | angular diffusion disabled | old T | full model')
        for ax,component in zip(axes,['primary_continuous','total_eq108_109']):
            ax.plot(fx,normalized(ref[component]),'k--',label='FLUKA')
            for angle,color in [(11,'#007f86'),(21,'#ca541c')]:
                x,c=runs[angle]
                ax.plot(x,normalized(c[component][SCORES[0]]),color=color,label=f'{angle}x{angle} full dose')
                ax.plot(x,normalized(c[component][SCORES[1]]),color=color,ls=':',label=f'{angle}x{angle} q=1 score')
            ax.set(xlim=(0,40),ylim=(-.02,1.06),xlabel='Depth (cm)',ylabel='Peak-normalized IDD',title=component)
            ax.grid(alpha=.25);ax.legend(fontsize=7)
        pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(13,5));ax.axis('off')
        rows=[]
        for component in ['primary_continuous','total_eq108_109']:
            for step in ['on','off']:
                r=next(r for r in angle_on if r['component']==component and r['angle_step']==step)
                rows.append([component,step,f"{r['mae_11_pp']:.6f} / {r['rmse_11_pp']:.6f}",
                    f"{r['mae_21_pp']:.6f} / {r['rmse_21_pp']:.6f}",
                    f"{r['delta_mae_pp']:+.6f} / {r['delta_rmse_pp']:+.6f}"])
        ax.table(cellText=rows,colLabels=['Component','Angle step','11 MAE/RMSE pp','21 MAE/RMSE pp','21−11 ΔMAE/RMSE pp'],
            cellLoc='center',loc='center').scale(1,1.7)
        ax.set_title('FLUKA errors | full dose | old T | same input tables and solver binary',pad=20)
        pdf.savefig(fig);plt.close(fig)
    REPORT.mkdir(exist_ok=True)
    lines=['# Water230：关闭角度步的完整模型结果','',
        '四组中的 Water230 11×11、21×21 已完成；两次都使用原求解器、旧 T、均匀角网格、primary+secondary 及横向输运。每条运行日志的角度 solver 耗时为0。以下误差按截负、各自峰值归一、无深度平移计算，单位 pp。','',
        '| 分量 | 角度步 | 11 MAE / RMSE | 21 MAE / RMSE | 21−11 ΔMAE / ΔRMSE |','|---|---|---:|---:|---:|']
    for r in angle_on:
        lines.append(f"| {r['component']} | {r['angle_step']} | {r['mae_11_pp']:.6f} / {r['rmse_11_pp']:.6f} | {r['mae_21_pp']:.6f} / {r['rmse_21_pp']:.6f} | {r['delta_mae_pp']:+.6f} / {r['delta_rmse_pp']:+.6f} |")
    lines += ['', '正的网格变化表示21网格对FLUKA的误差变大。角度步关闭后 primary 不随角网格改变；total 仍可受 secondary 的离轴源和角度求积影响。完整图见 `idd_comparison.pdf`；所有分量、两种配对剂量计分和原始剂量误差见 CSV。',
        '', 'Water100 的均匀11×11、21×21完整运行仍在后台进行；全部完成后的合并报告写到父目录。', '']
    (REPORT/'README.md').write_text('\n'.join(lines))
    write(REPORT/'summary.json',dict(complete=True,case=case,metrics=metrics,grid_comparison=grid,
        angle_on_off_comparison=angle_on,reference_sha256=ref_hash,
        angular_solver_calls={str(a):json.loads((OUT/f'{case}_angle{a}_T_old_noangle/status.json').read_text())['angular_solver_calls'] for a in [11,21]},
        full_water100_pending=True))
    print(json.dumps(angle_on,indent=2))


if __name__=='__main__':main()
