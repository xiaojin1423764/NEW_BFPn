"""Measure Water230 IDD self-convergence on complete uniform 11/21/41 runs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.optimize import brentq

from analyze_dose_formula_matrix import COMPONENTS, SCORES, errors, refs
from analyze_water_dst import normalized, crossing
from run_low_energy_stopping_audit import ROOT, digest, write

BASE=ROOT/'eq112_113_weak_reference_secondary/water230_pcg_psi_order'
OUT=ROOT/'water230_angle_idd_convergence'
ANGLES=(11,21,41)
SPACING={n:2/(n+1) for n in ANGLES}


def canonical(command):
    c=list(command[2:])
    for flag in ['--nmu','--nom','--output-dir']:
        i=c.index(flag);del c[i:i+2]
    return c


def effective_order(e1,e2):
    ratio=e1/e2
    def f(p):
        return (SPACING[11]**p-SPACING[21]**p)/(SPACING[21]**p-SPACING[41]**p)-ratio
    try:p=brentq(f,-10,20)
    except ValueError:p=float('nan')
    return float(p)


def main():
    x_ref,ref,ref_hash=refs('water230');runs={};manifests={};metrics=[]
    for n in ANGLES:
        folder=BASE/f'angle{n}/fluka_S'
        status=json.loads((folder/'status.json').read_text());assert status['complete']
        manifest=json.loads((folder/'run_manifest.json').read_text())
        assert manifest['grid']==dict(nx=2000,ny=14,nz=14,ng=500,nmu=n,nom=n)
        assert '--no-angle' not in manifest['command']
        assert digest(folder/'energy_moments.txt')==status['moments_sha256']
        manifests[n]=manifest
        d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        assert len(d)==2000 and np.all(np.isfinite(d['depth_cm']))
        runs[n]=(d['depth_cm'],{key:d[field] for key,(field,_) in COMPONENTS.items()})
    base=manifests[11]
    # Commands and physical/source inputs match except angular resolution,
    # output path and the previously validated 21-grid binary revision.
    for n,m in manifests.items():
        assert canonical(m['command'])==canonical(base['command'])
        assert m['inputs_sha256']==base['inputs_sha256']
        assert m['grid']['nx']==base['grid']['nx'] and m['grid']['ng']==base['grid']['ng']
        assert m['grid']['ny']==base['grid']['ny'] and m['grid']['nz']==base['grid']['nz']
    x=runs[11][0]
    for n in ANGLES[1:]:np.testing.assert_array_equal(x,runs[n][0])
    fluka={key:np.interp(x,x_ref,normalized(ref[key])) for key in COMPONENTS}
    self_rows=[];ref_rows=[]
    for comp in COMPONENTS:
        norm={n:100*normalized(runs[n][1][comp]) for n in ANGLES}
        reference=normalized(ref[comp])
        plateau_end=min(6.,crossing(x_ref,reference,.5,distal=False))
        plateau=(x>0)&(x<plateau_end)&(fluka[comp]>.1)
        assert plateau.any(), comp
        for n in ANGLES:
            mae,rmse=errors(norm[n],100*fluka[comp])
            pmae,prmse=errors(norm[n][plateau],100*fluka[comp][plateau])
            ref_rows.append(dict(component=comp,angle=n,mae_vs_fluka_pp=mae,rmse_vs_fluka_pp=rmse,
                plateau_mae_pp=pmae,plateau_rmse_pp=prmse,full_nodes=len(x),
                plateau_nodes=int(plateau.sum()),plateau_end_cm=plateau_end))
        pairs=[]
        for a,b in [(11,21),(21,41)]:
            mae,rmse=errors(norm[a],norm[b]);pairs.append((mae,rmse))
            self_rows.append(dict(component=comp,coarse_angle=a,fine_angle=b,
                self_MAE_pp=mae,self_RMSE_pp=rmse))
        self_rows[-2]['observed_order_from_MAE']=effective_order(pairs[0][0],pairs[1][0])
        self_rows[-2]['adjacent_error_ratio_MAE']=pairs[0][0]/pairs[1][0]
        self_rows[-1]['observed_order_from_MAE']=float('nan')
        self_rows[-1]['adjacent_error_ratio_MAE']=float('nan')
        self_rows[-2]['observed_order_from_RMSE']=effective_order(pairs[0][1],pairs[1][1])
        self_rows[-2]['adjacent_error_ratio_RMSE']=pairs[0][1]/pairs[1][1]
        self_rows[-1]['observed_order_from_RMSE']=float('nan')
        self_rows[-1]['adjacent_error_ratio_RMSE']=float('nan')
    OUT.mkdir(exist_ok=True)
    for name,rows in [('idd_self_convergence.csv',self_rows),('fluka_errors.csv',ref_rows)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with PdfPages(OUT/'angle_idd_convergence.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
        fig.suptitle('Water230 complete model | uniform 11x11 / 21x21 / 41x41')
        for ax,comp in zip(axes.flat,COMPONENTS):
            ax.plot(x_ref,normalized(ref[comp]),'k--',label='FLUKA')
            for n,color in zip(ANGLES,['#007f86','#ca541c','#7752a1']):
                xx,curves=runs[n]
                ax.plot(xx,normalized(curves[comp]),color=color,label=f'{n}x{n}')
            ax.set(xlim=(0,40),ylim=(-.02,1.06),xlabel='Depth (cm)',ylabel='peak-normalized IDD',title=comp)
            ax.grid(alpha=.25);ax.legend(fontsize=8)
        pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
        fig.suptitle('Self-difference of independently peak-normalized IDD curves')
        for ax,comp in zip(axes.flat,COMPONENTS):
            norm={n:100*normalized(runs[n][1][comp]) for n in ANGLES}
            for a,b,color,label in [(11,21,'#007f86','11 vs 21'),(21,41,'#ca541c','21 vs 41')]:
                ax.plot(x,norm[b]-norm[a],color=color,label=label)
            ax.axhline(0,color='black',lw=.7);ax.set(xlim=(0,40),xlabel='Depth (cm)',ylabel='IDD difference (pp)',title=comp)
            ax.grid(alpha=.25);ax.legend()
        pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(14,6));ax.axis('off')
        rows=[]
        for comp in COMPONENTS:
            s11=next(r for r in self_rows if r['component']==comp and r['coarse_angle']==11)
            s21=next(r for r in self_rows if r['component']==comp and r['coarse_angle']==21)
            f=[next(r for r in ref_rows if r['component']==comp and r['angle']==n) for n in ANGLES]
            rows.append([comp,
                f"{s11['self_MAE_pp']:.4f}/{s11['self_RMSE_pp']:.4f}",
                f"{s21['self_MAE_pp']:.4f}/{s21['self_RMSE_pp']:.4f}",
                f"{s11['observed_order_from_MAE']:.2f}/{s11['observed_order_from_RMSE']:.2f}",
                ' | '.join(f"{r['mae_vs_fluka_pp']:.3f}/{r['rmse_vs_fluka_pp']:.3f}" for r in f)])
        ax.table(cellText=rows,colLabels=['Component','self MAE/RMSE 11→21','self MAE/RMSE 21→41',
            'effective p MAE/RMSE','FLUKA MAE/RMSE at 11 | 21 | 41'],cellLoc='center',loc='center',
            colWidths=[.19,.18,.18,.17,.28]).scale(1,1.8)
        ax.set_title('All errors in percentage points; complete Nx=2000 histories',pad=20)
        pdf.savefig(fig);plt.close(fig)
    summary=dict(complete=True,case='water230',angle_grids=list(ANGLES),depth_steps=2000,energy_groups=500,
        lateral_cells=[14,14],metric='Clip negatives and independently peak-normalize each curve; compare on same 2000 depth nodes; pp.',
        self_convergence=self_rows,fluka_errors=ref_rows,
        full_interval='0 < x <= 40 cm',
        plateau_definition='0 < x < min(6 cm, FLUKA proximal P50), normalized FLUKA dose > 0.1; same native-peak normalization as full interval.',
        configs={str(n):dict(binary_sha256=manifests[n]['binary_sha256'],
            manifest_sha256=digest(BASE/f'angle{n}/fluka_S/run_manifest.json'),
            dose_sha256=digest(BASE/f'angle{n}/fluka_S/dose_components_audit.csv')) for n in ANGLES},
        common_inputs_sha256=base['inputs_sha256'],fluka_reference_sha256=ref_hash,
        limitations=['Three angular grids provide a trend and an effective order, not proof of asymptotic convergence.',
            'The 21-grid run uses a different optimized binary revision; the existing PCG validation documents its numerical parity with the surrounding 11/41 runs.',
            'Grid self-difference convergence does not imply convergence to FLUKA; reference errors are tabulated separately.',
            'Peak normalization is per curve, matching the project Figure9 error convention.'])
    write(OUT/'summary.json',summary)
    lines=['# Water230：均匀角网格 11/21/41 的完整 IDD 自收敛','',
        '使用完整 2000 深度步、500 能群、14×14 横向网格的 PCG runs。三次运行的物理输入哈希、深度/能量/横向设置和 solver 参数一致，均开启角度步；输出深度节点相同。MAE/RMSE 均按截负、各曲线独立峰值归一，在全部2000深度点比较，单位 pp。','',
        '“自差”表示两条计算 IDD 曲线彼此的差；“FLUKA误差”表示各自计算曲线与 FLUKA 的差。这两类数值分开列出。','',
        '| 分量 | self MAE/RMSE 11→21 | self MAE/RMSE 21→41 | 拟合阶 p (MAE/RMSE) | FLUKA MAE/RMSE：11 | 21 | 41 |',
        '|---|---:|---:|---:|---:|']
    for comp in COMPONENTS:
        s11=next(r for r in self_rows if r['component']==comp and r['coarse_angle']==11)
        s21=next(r for r in self_rows if r['component']==comp and r['coarse_angle']==21)
        f=[next(r for r in ref_rows if r['component']==comp and r['angle']==n) for n in ANGLES]
        lines.append(f"| {comp} | {s11['self_MAE_pp']:.6f} / {s11['self_RMSE_pp']:.6f} | {s21['self_MAE_pp']:.6f} / {s21['self_RMSE_pp']:.6f} | {s11['observed_order_from_MAE']:.3f} / {s11['observed_order_from_RMSE']:.3f} | "+'; '.join(f"{r['mae_vs_fluka_pp']:.6f} / {r['rmse_vs_fluka_pp']:.6f}" for r in f)+' |')
    lines += ['', '## 角度网格：全域与平台对 FLUKA 的误差','',
        '全域为 0<x≤40 cm，共2000点；平台为 0<x<min(6 cm, FLUKA近端P50)，且归一化FLUKA剂量>0.1。两者使用同一套原生峰归一化曲线，不在平台内重新归一化。单位均为pp。','',
        '| 分量 | 角网格 | 全域 MAE / RMSE | 平台 MAE / RMSE | 平台点数 |',
        '|---|---:|---:|---:|---:|']
    for r in ref_rows:
        lines.append(f"| {r['component']} | {r['angle']}×{r['angle']} | {r['mae_vs_fluka_pp']:.6f} / {r['rmse_vs_fluka_pp']:.6f} | {r['plateau_mae_pp']:.6f} / {r['plateau_rmse_pp']:.6f} | {r['plateau_nodes']} |")
    lines += ['', '## 解读','',
        'self MAE/RMSE 的 21→41 小于11→21，表示这三个分辨率上计算曲线之间的差在缩小；有效阶由实际角步长 h=2/(N+1) 拟合。它还不能单独证明渐近角度收敛。FLUKA MAE/RMSE 是否也下降，要看最后一列；self 差减小并不要求参考误差同步减小。','',
        '所有运行的逐步剂量输出均完整。11、21、41网格均使用同一角度扩散模型；21网格二进制修订不同，但已有完整 PCG 检查和优化前后回归记录，详见 [PCG运行说明](../eq112_113_weak_reference_secondary/water230_pcg_psi_order/README.md)。文件哈希和共同输入哈希保存在 `summary.json`。','',
        '曲线及差值图见 `angle_idd_convergence.pdf`；数据见 `idd_self_convergence.csv`、`fluka_errors.csv`。','']
    (OUT/'README.md').write_text('\n'.join(lines))
    print(json.dumps({'self':self_rows,'fluka':ref_rows},indent=2))


if __name__=='__main__':main()
