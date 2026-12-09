"""Compare uniform 11/21 no-angular-diffusion IDD against FLUKA."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_dose_formula_matrix import COMPONENTS, SCORES, refs, errors
from analyze_water_dst import normalized
from run_low_energy_stopping_audit import ROOT, digest, write
from run_dose_formula_matrix import OUT as ANGLE_ON

OUT=ROOT/'noangle_grid_dose'


def comparable_command(cmd):
    cmd=list(cmd)[1:]
    cmd[cmd.index('--output-dir')+1]='<output>'
    return [value for value in cmd if value!='--no-angle']


def main():
    metrics=[];runs={};references={};moments={}
    for case in ['water230','water100']:
        fx,ref,refhash=refs(case);references[case]=(fx,ref)
        for angle in [11,21]:
            folder=OUT/f'{case}_angle{angle}_T_old_noangle'
            status=json.loads((folder/'status.json').read_text());assert status['complete']
            manifest=json.loads((folder/'run_manifest.json').read_text())
            on_manifest_path=ANGLE_ON/f'{case}_angle{angle}_T_old/run_manifest.json'
            on_manifest=json.loads(on_manifest_path.read_text())
            assert comparable_command(manifest['command'])==comparable_command(on_manifest['command'])
            assert manifest['binary_sha256']==on_manifest['binary_sha256']
            assert manifest['inputs_sha256']==on_manifest['inputs_sha256']
            assert '--no-angle' in manifest['command'] and manifest['uniform_angular_grid']
            assert '--primary-only' not in manifest['command'] and '--no-transport' not in manifest['command']
            assert status['angular_solver_calls']==0
            for filename,sha in status['outputs_sha256'].items():assert digest(folder/filename)==sha
            d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
            s=np.genfromtxt(folder/'small_angle_dose.csv',delimiter=',',names=True)
            x=d['depth_cm'];np.testing.assert_array_equal(x,s['depth_cm']);assert len(x)==2000
            moments[case,angle]=np.loadtxt(folder/'energy_moments.txt').reshape(2000,500,5)
            curves={}
            for component,(field,_) in COMPONENTS.items():
                curves[component]={SCORES[0]:d[field],SCORES[1]:s[component]}
                for score,y in curves[component].items():
                    ref_norm=np.interp(x,fx,normalized(ref[component]))
                    ref_raw=np.interp(x,fx,ref[component])
                    mae,rmse=errors(100*normalized(y),100*ref_norm)
                    raw_mae,raw_rmse=errors(y,ref_raw)
                    metrics.append(dict(case=case,angle=angle,component=component,score=score,
                        mae_pp=mae,rmse_pp=rmse,raw_mae_MeV_per_cm=raw_mae,
                        raw_rmse_MeV_per_cm=raw_rmse,peak=float(max(y)),
                        peak_depth_cm=float(x[np.argmax(y)]),negative_samples=int(np.count_nonzero(y<0))))
            runs[case,angle]=(x,curves)

    grid=[];psi_grid=[]
    for case in ['water230','water100']:
        for k in [3,4]:
            a=moments[case,11][:,:,k];b=moments[case,21][:,:,k]
            psi_grid.append(dict(case=case,component=f'psi{k-2}',
                integrated_psi_relative_L1=float(np.sum(np.abs(b-a))/np.sum(np.abs(a)))))
        for component in COMPONENTS:
            for score in SCORES:
                a=next(r for r in metrics if r['case']==case and r['angle']==11 and r['component']==component and r['score']==score)
                b=next(r for r in metrics if r['case']==case and r['angle']==21 and r['component']==component and r['score']==score)
                x,y11=runs[case,11];_,y21=runs[case,21]
                nmae,nrmse=errors(100*normalized(y11[component][score]),100*normalized(y21[component][score]))
                grid.append(dict(case=case,component=component,score=score,
                    delta_MAE_21_minus_11_pp=b['mae_pp']-a['mae_pp'],
                    delta_RMSE_21_minus_11_pp=b['rmse_pp']-a['rmse_pp'],
                    grid_difference_MAE_pp=nmae,grid_difference_RMSE_pp=nrmse))
    for name,rows in [('metrics.csv',metrics),('grid_comparison.csv',grid),('psi_grid_comparison.csv',psi_grid)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    with (ANGLE_ON/'metrics.csv').open() as f:
        on_metrics=list(csv.DictReader(f))
    on_off=[]
    for case in ['water230','water100']:
        for component in ['primary_continuous','total_eq108_109']:
            for enabled,source in [(True,on_metrics),(False,metrics)]:
                pair=[]
                for angle in [11,21]:
                    a=next(r for r in source if r['case']==case and int(r['angle'])==angle
                        and r['component']==component and r['score']==SCORES[0])
                    pair.append(a)
                on_off.append(dict(case=case,component=component,angle_solver='on' if enabled else 'off',
                    mae_11_pp=float(pair[0]['mae_pp']),rmse_11_pp=float(pair[0]['rmse_pp']),
                    mae_21_pp=float(pair[1]['mae_pp']),rmse_21_pp=float(pair[1]['rmse_pp']),
                    delta_mae_pp=float(pair[1]['mae_pp'])-float(pair[0]['mae_pp']),
                    delta_rmse_pp=float(pair[1]['rmse_pp'])-float(pair[0]['rmse_pp'])))
    with (OUT/'angle_on_off_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(on_off[0]));w.writeheader();w.writerows(on_off)

    colors={11:'#007f86',21:'#ca541c'}
    with PdfPages(OUT/'idd_comparison.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
        fig.suptitle('Uniform angular grids; angular diffusion disabled; original T')
        for row,case in enumerate(['water230','water100']):
            fx,ref=references[case]
            for col,component in enumerate(['primary_continuous','total_eq108_109']):
                ax=axes[row,col]
                ax.plot(fx,normalized(ref[component]),'k--',label='FLUKA')
                for angle in [11,21]:
                    x,curves=runs[case,angle]
                    for score,ls in zip(SCORES,['-',':']):
                        y=normalized(curves[component][score])
                        ax.plot(x,y,color=colors[angle],ls=ls.strip(),label=f'{angle}x{angle}, {score}')
                ax.set(xlim=(0,40 if case=='water230' else 10),ylim=(-.02,1.06),
                    xlabel='Depth (cm)',ylabel='Peak-normalized IDD',title=f'{case} | {component}')
                ax.grid(alpha=.25);ax.legend(fontsize=7)
        pdf.savefig(fig);fig.savefig(OUT/'idd_comparison.png',dpi=160);plt.close(fig)

        fig,ax=plt.subplots(figsize=(13,7));ax.axis('off')
        rows=[]
        for case in ['water230','water100']:
            for component,label in [('primary_continuous','Continuous primary'),('total_eq108_109','Total')]:
                for angle in [11,21]:
                    v=[r for r in metrics if (r['case'],r['component'],r['angle'])==(case,component,angle)]
                    f=next(r for r in v if r['score']==SCORES[0]);s=next(r for r in v if r['score']==SCORES[1])
                    rows.append([case,str(angle),label,f"{f['mae_pp']:.4f} / {f['rmse_pp']:.4f}",f"{s['mae_pp']:.4f} / {s['rmse_pp']:.4f}"])
        ax.table(cellText=rows,colLabels=['Case','Grid','Component','Full dose MAE / RMSE (pp)','q=1 score MAE / RMSE (pp)'],
            cellLoc='center',loc='center',colWidths=[.12,.1,.22,.28,.28]).scale(1.0,1.8)
        ax.set_title('FLUKA errors | negatives clipped, each curve normalized to its own peak',pad=20)
        pdf.savefig(fig);plt.close(fig)

        fig,ax=plt.subplots(figsize=(13,7));ax.axis('off')
        table=[[r['case'],r['component'],r['angle_solver'],
            f"{r['mae_11_pp']:.6f} / {r['rmse_11_pp']:.6f}",
            f"{r['mae_21_pp']:.6f} / {r['rmse_21_pp']:.6f}",
            f"{r['delta_mae_pp']:+.3e} / {r['delta_rmse_pp']:+.3e}"] for r in on_off]
        ax.table(cellText=table,colLabels=['Case','Component','Angular step',
            '11 MAE / RMSE pp','21 MAE / RMSE pp','21-11 MAE / RMSE pp'],
            cellLoc='center',loc='center',colWidths=[.1,.2,.1,.2,.2,.2]).scale(1,1.8)
        ax.set_title('Uniform grids | full dose | old T | primary+secondary and transverse transport retained',pad=20)
        pdf.savefig(fig);plt.close(fig)

        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
        for row,case in enumerate(['water230','water100']):
            for col,component in enumerate(['primary_continuous','total_eq108_109']):
                ax=axes[row,col]
                for score,ls in zip(SCORES,['-',':']):
                    for key,color,label in [('mae_pp','#007f86','MAE'),('rmse_pp','#ca541c','RMSE')]:
                        ax.plot([11,21],[next(r for r in metrics if r['case']==case and r['angle']==a and r['component']==component and r['score']==score)[key] for a in [11,21]],
                            color=color,ls=ls.strip(),marker='o',label=f'{label} {score}')
                ax.set(title=f'{case} | {component}',xlabel='Uniform angular nodes',ylabel='Error (pp)',xticks=[11,21]);ax.grid(alpha=.25);ax.legend(fontsize=7)
        pdf.savefig(fig);plt.close(fig)

    write(OUT/'summary.json',dict(complete=True,angular_solver='disabled',uniform_grid=True,T='old',
        metrics=metrics,grid_comparison=grid,psi_grid_comparison=psi_grid,angle_on_off_comparison=on_off,
        convention='MAE/RMSE in percentage points after clipping negatives and independently normalizing each curve. FLUKA normalized on native depth then interpolated. Raw absolute errors are also reported. No depth shift.',
        references={case:hashes for case,(_,_,hashes) in [(c,refs(c)) for c in ['water230','water100']]},
        caveats=['11 and 21 grids do not establish a convergence order.',
                 'Primary starts only on the central angular node. The secondary source still creates off-axis secondary particles and uses angular quadrature.',
                 'The q=1 paired score is diagnostic; use the full-dose score for the main comparison.']))
    lines=['# 均匀11/21角网格，关闭角扩散后的 IDD 误差','',
        '**已完成 Water230 和 Water100 四组计算。** 使用统一角域上的均匀11×11、21×21网格，传入 `--no-angle`，保留角度求积、横向输运、primary+secondary 与原始 T。没有调用角度扩散 solver。','',
        'MAE/RMSE按与既有 Figure9 验证相同口径计算：每条曲线截负后独立峰归一，参考先在原生深度网格归一再插值；不作深度平移。单位百分点(pp)。同时保留未归一化的绝对误差。q=1列是同一 ψ 的计分对照；结论以完整剂量公式为主。','',
        '| 算例 | 网格 | 分量 | 完整剂量 MAE / RMSE (pp) | q=1 计分 MAE / RMSE (pp) |','|---|---:|---|---:|---:|']
    for case in ['water230','water100']:
        for component in ['primary_continuous','total_eq108_109']:
            for angle in [11,21]:
                f=next(r for r in metrics if r['case']==case and r['angle']==angle and r['component']==component and r['score']==SCORES[0])
                s=next(r for r in metrics if r['case']==case and r['angle']==angle and r['component']==component and r['score']==SCORES[1])
                lines.append(f"| {case} | {angle}×{angle} | {component} | {f['mae_pp']:.6f} / {f['rmse_pp']:.6f} | {s['mae_pp']:.6f} / {s['rmse_pp']:.6f} |")
    lines += ['', '## 11→21变化','', '| 算例 | 分量 | 完整剂量 ΔMAE / ΔRMSE (pp) | q=1计分 ΔMAE / ΔRMSE (pp) |','|---|---|---:|---:|']
    for case in ['water230','water100']:
        for component in COMPONENTS:
            f=next(r for r in grid if r['case']==case and r['component']==component and r['score']==SCORES[0])
            s=next(r for r in grid if r['case']==case and r['component']==component and r['score']==SCORES[1])
            lines.append(f"| {case} | {component} | {f['delta_MAE_21_minus_11_pp']:+.6f} / {f['delta_RMSE_21_minus_11_pp']:+.6f} | {s['delta_MAE_21_minus_11_pp']:+.6f} / {s['delta_RMSE_21_minus_11_pp']:+.6f} |")
    lines += ['', '正值表示21网格误差增大。两层网格只能回答本次离散改变后误差如何变化，不能估计收敛阶。primary 初始束流仅占中心轴向角节点；secondary 源仍会产生离轴粒子，因此关闭角度 solver 后，次级源的角度离散、离轴能量推进、横向输运及角度求积仍可随11→21网格改变。primary 与 secondary/total 的趋势应分别判断。','',
        '## 与角度步开启时的直接对照','',
        '| 算例 | 分量 | 角度步 | 11 MAE / RMSE (pp) | 21 MAE / RMSE (pp) | 21−11 ΔMAE / ΔRMSE (pp) |',
        '|---|---|---|---:|---:|---:|']
    for r in on_off:
        lines.append(f"| {r['case']} | {r['component']} | {r['angle_solver']} | {r['mae_11_pp']:.6f} / {r['rmse_11_pp']:.6f} | {r['mae_21_pp']:.6f} / {r['rmse_21_pp']:.6f} | {r['delta_mae_pp']:+.3e} / {r['delta_rmse_pp']:+.3e} |")
    lines += ['',
        '角度步开启数据来自上一轮 `dose_formula_matrix_water/metrics.csv`，使用完整剂量公式。关闭角度步不会恢复与 FLUKA 相同的物理输运；观察到某项误差不下降，不能单独作为角度 solver 或剂量公式存在错误的证明。','',
        '## 计算与回归','',
        '四组均使用上一轮 dose_formula_matrix_water 的同一程序，唯一物理开关变化为 --no-angle；未修改 solver 源码或引入物理修正。所有输入物理表与参数保持一致。','',
        '完整报告见 `idd_comparison.pdf`，数值明细见 `metrics.csv`、`grid_comparison.csv`、`summary.json`。所有命令、网格和输入哈希记录在各运行目录 `run_manifest.json`。','']
    (OUT/'README.md').write_text('\n'.join(lines))
    print(json.dumps(grid,indent=2))


if __name__=='__main__':main()
