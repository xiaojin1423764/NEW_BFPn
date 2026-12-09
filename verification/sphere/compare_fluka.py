#!/usr/bin/env python3
"""Compare signed BFP sphere IDDs against independently simulated FLUKA data."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def peak(data):
    i=int(np.argmax(data[:,1]))
    return dict(depth_cm=float(data[i,0]),value=float(data[i,1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--solver',type=Path,default=HERE/'results/water100-full')
    p.add_argument('--fluka',type=Path,default=HERE/'results/fluka-water100')
    args=p.parse_args()
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    metrics={}
    for row,case in enumerate(['radial','tilted']):
        solver=args.solver/case;reference=args.fluka/case
        meta=json.loads((reference/'run_manifest.json').read_text())
        bfp=np.loadtxt(solver/'idd_total_output.txt')
        fluka=np.loadtxt(reference/'idd_total.csv',delimiter=',')
        protons=np.loadtxt(reference/'idd_all_protons.csv',delimiter=',')
        primary=np.loadtxt(reference/'idd_beam_primary.csv',delimiter=',')
        if meta['status']!='complete':raise ValueError(f'FLUKA {case} is incomplete')
        x=fluka[:,0];step=float(np.median(np.diff(x)))
        y=np.interp(x,bfp[:,0],bfp[:,1])
        ymax=float(y.max());fmax=float(fluka[:,1].max())
        error=100*(y/ymax-fluka[:,1]/fmax)
        entry=dict(histories=meta['total_histories'],bfp_peak=peak(bfp),fluka_peak=peak(fluka),
            peak_position_difference_mm=10*(peak(bfp)['depth_cm']-peak(fluka)['depth_cm']),
            bfp_integrated_dose=float(bfp[:,1].sum()*step),
            fluka_integrated_dose=float(fluka[:,1].sum()*step),
            fluka_all_proton_integrated_dose=float(protons[:,1].sum()*step),
            fluka_beam_primary_integrated_dose=float(primary[:,1].sum()*step),
            fluka_peak_relative_SE_percent=float(fluka[np.argmax(fluka[:,1]),2]),
            bfp_minimum_signed_dose=float(bfp[:,1].min()))
        for name,mask in [('0_40_cm',(x>=0)&(x<=40)),('0_10_cm',(x>=0)&(x<=10))]:
            entry[name]=dict(MAE_pp=float(np.mean(abs(error[mask]))),RMSE_pp=float(np.sqrt(np.mean(error[mask]**2))))
        metrics[case]=entry
        ax=axes[row,0]
        se=fluka[:,1]*fluka[:,2]/100
        ax.plot(bfp[:,0],bfp[:,1],label='BFP preview: primary + secondary',color='C0')
        ax.plot(x,fluka[:,1],label='FLUKA: all particles',color='C1')
        ax.fill_between(x,fluka[:,1]-se,fluka[:,1]+se,color='C1',alpha=.2,label='FLUKA ±1 SE')
        ax.plot(x,protons[:,1],ls='--',color='C2',lw=1,label='FLUKA: all protons')
        ax.plot(x,primary[:,1],ls=':',color='0.3',lw=1,label='FLUKA: BEAMPART')
        ax.set(xlim=(0,12),xlabel='AB depth (cm)',ylabel='IDD (MeV cm²/g per incident proton)',title=case+' — absolute dose')
        ax=axes[row,1]
        ax.plot(x,y/ymax,label='BFP preview',color='C0')
        ax.plot(x,fluka[:,1]/fmax,label='FLUKA all particles',color='C1')
        ax.set(xlim=(6.5,9.5),xlabel='AB depth (cm)',ylabel='Independently peak-normalized IDD',title=case+' — peak detail')
        for ax in axes[row]:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f"R=20 cm water sphere, 100 MeV | FLUKA: {meta['total_histories']:,} histories per incidence | BFP: unconverged preview",fontsize=12)
    output=args.solver/'sphere_vs_fluka'
    fig.savefig(output.with_suffix('.png'),dpi=180)
    fig.savefig(output.with_suffix('.pdf'))
    plt.close(fig)
    (args.fluka/'comparison_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    text=['# 球体 FLUKA 参考解','',
      '半径 20 cm、水、100 MeV、球面点源；径向和上方 5° 入射各 4×50,000 = 200,000 条历史。',
      '采用 FLUKA 4-5.2 HADROTHE；球外为吸收边界。AB 深度为 FLUKA z+20 cm，2000 箱，箱宽 0.02 cm。','',
      'DOSE 以完整 40×40×0.02 cm³ 笛卡尔箱归一化，乘横向面积 1600 cm² 和 1000 后为 MeV·cm²/g/入射粒子；不按球截面面积再次归一化。',
      '三个通道分别为全部粒子、PROTON（全部质子）和 BEAMPART（原束流粒子）。BFP 初级+次级质子模型与 FLUKA 全粒子剂量并非相同物种定义。',
      '束流为零横向宽度、零角发散；采用 FLUKA 高斯动量分布，按 dE/dp=β 将标称 σE=1 MeV 换算为动量 FWHM。这不是严格的高斯动能分布。',
      '为避免球面几何容差，起点沿射线内移 10⁻⁶ cm。FLUKA 默认质子阈值为 0.3 MeV；BFP 的能量下界为 1 MeV并有自己的截断计分。','',
      'BFP 为 2000 步、24×24 横向区间、128 能群、5×5 角度的未收敛预览；保留原始负欠冲，不调整参数、位置或原始幅值以贴合 FLUKA。','',
      '| 入射 | BFP 峰位 cm | FLUKA 峰位 cm | 峰位差 mm | FLUKA 峰处相对 SE % | 0–10 cm MAE / RMSE pp |',
      '|---|---:|---:|---:|---:|---:|']
    for case,m in metrics.items():
        e=m['0_10_cm']
        text.append(f"| {case} | {m['bfp_peak']['depth_cm']:.3f} | {m['fluka_peak']['depth_cm']:.3f} | {m['peak_position_difference_mm']:+.3f} | {m['fluka_peak_relative_SE_percent']:.3f} | {e['MAE_pp']:.3f} / {e['RMSE_pp']:.3f} |")
    text.extend(['','形状误差各曲线独立峰归一化，单位为百分点 pp；原始峰值、积分与 0–40 cm 指标见 `comparison_metrics.json`。',
                 '统计误差来自 4 个独立批次的 USRBIN 合并结果；低剂量尾部相对误差可能较大。','',
                 '输入、随机数、版本、可执行文件 SHA-256 和历史数核验见各算例 `run_manifest.json`。',
                 '图：`../water100-full/sphere_vs_fluka.pdf`。'])
    (args.fluka/'README.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(metrics,indent=2))
    print(output.with_suffix('.pdf'))

if __name__=='__main__':main()
