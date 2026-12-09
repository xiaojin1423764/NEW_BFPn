"""Estimate the fixed-angle Water230 depth-step limit from existing runs."""
import csv
import json
from pathlib import Path

import numpy as np

from analyze_dose_formula_matrix import errors, refs
from analyze_water_dst import normalized
from run_low_energy_stopping_audit import ROOT, digest, write


def main():
    base=ROOT/'water230_depth_energy_order_angle11'
    out=base/'dose_vs_fluka'
    fx,reference,refhash=refs('water230')
    fields={'primary_continuous':'primary_continuous','total_eq108_109':'last_total'}
    curves={};raw={};metrics=[]
    indices={1000:slice(1,None,2),2000:slice(3,None,4),4000:slice(7,None,8)}
    x_common=None
    for nx in [1000,2000,4000]:
        d=np.genfromtxt(base/f'nx{nx}_ng500/dose_components_audit.csv',delimiter=',',names=True)
        x=d['depth_cm'][indices[nx]]
        if x_common is None:x_common=x
        else:np.testing.assert_allclose(x,x_common,rtol=0,atol=2e-14)
        raw[nx]={};curves[nx]={}
        for comp,field in fields.items():
            raw[nx][comp]=d[field][indices[nx]]
            # Match the established metric: normalize each full native-grid
            # solution to its native peak before restricting to common nodes.
            curves[nx][comp]=normalized(d[field])[indices[nx]]
            mae,rmse=errors(100*curves[nx][comp],100*np.interp(x_common,fx,normalized(reference[comp])))
            metrics.append(dict(grid=f'nx{nx}',component=comp,mae_pp=mae,rmse_pp=rmse))
    order=1.9010920616896902
    extrapolations=[];band_rows=[]
    for p in [2.0,order]:
        ratio=2**p
        for comp in fields:
            estimate=(ratio*raw[4000][comp]-raw[2000][comp])/(ratio-1)
            estimate=np.maximum(estimate,0)
            curve=100*normalized(estimate)
            target=100*np.interp(x_common,fx,normalized(reference[comp]))
            residual=curve-target
            mae,rmse=errors(curve,target)
            extrapolations.append(dict(component=comp,assumed_order=p,mae_pp=mae,rmse_pp=rmse,
                raw_peak=float(np.max(estimate)),peak_depth_cm=float(x_common[np.argmax(estimate)])))
            for lo,hi in [(0,6),(6,30),(30,35),(35,40)]:
                sel=(x_common>lo)&(x_common<=hi);e=residual[sel]
                band_rows.append(dict(component=comp,assumed_order=p,depth_band_cm=f'({lo},{hi}]',nodes=int(sel.sum()),
                    signed_mean_pp=float(np.mean(e)),mae_pp=float(np.mean(np.abs(e))),
                    rmse_pp=float(np.sqrt(np.mean(e*e))),max_abs_pp=float(np.max(np.abs(e)))))
    with (out/'depth_limit_extrapolation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(extrapolations[0]));w.writeheader();w.writerows(extrapolations)
    result=dict(case='water230',fixed_angular_grid=[11,11],energy_groups=500,
        depth_grids=[1000,2000,4000],comparison_depth_nodes=500,
        common_depth_start_cm=float(x_common[0]),common_depth_spacing_cm=float(x_common[1]-x_common[0]),
        method='Pointwise raw-dose Richardson extrapolation using Nx2000 and Nx4000, followed by negative clipping and independent peak normalization; common-depth FLUKA comparison.',
        curve_observed_order=order,actual_grid_metrics=metrics,extrapolated_limit_metrics=extrapolations,
        extrapolated_error_by_depth_band=band_rows,
        reference_sha256=refhash,
        limitations=['Only estimates the depth limit at fixed uniform angular grid 11x11 and fixed energy grid Ng=500.',
            'The extrapolated curve is diagnostic; the observed curve order is a global norm and need not hold pointwise.',
            'The pointwise p=2 estimate is second-order Richardson; p=1.901 estimate tests sensitivity to the measured global self-order.',
            'No angular-grid continuum limit is inferred.'])
    write(out/'depth_limit_extrapolation.json',result)
    lines=['# Water230 固定 11×11 角网格的深度步极限估计','',
        '使用已有 Nx=1000/2000/4000、Ng=500 运行。先将 Nx2000 与 Nx4000 的原始 dose 在相同 500 个深度点上作 Richardson 外推，再截负、按外推曲线自身峰值归一，并与同点 FLUKA 比较。该估计只回答固定角网格下深度步的极限，不是角网格或完整模型的联合极限。','',
        '| 曲线 | Nx | MAE / RMSE (pp) |','|---|---:|---:|']
    for r in metrics:
        lines.append(f"| {r['component']} | {r['grid'][2:]} | {r['mae_pp']:.6f} / {r['rmse_pp']:.6f} |")
    lines += ['', '| 曲线 | 假定深度阶 | 外推极限 MAE / RMSE (pp) | 外推峰 / cm |','|---|---:|---:|---:|']
    for r in extrapolations:
        lines.append(f"| {r['component']} | {r['assumed_order']:.3f} | {r['mae_pp']:.6f} / {r['rmse_pp']:.6f} | {r['peak_depth_cm']:.3f} |")
    lines += ['', '## p=2 外推残差按深度区间','',
        '| 曲线 | 深度 cm | 有符号均值 | MAE | RMSE | 最大绝对差 |','|---|---|---:|---:|---:|---:|']
    for r in band_rows:
        if r['assumed_order']==2.0:
            lines.append(f"| {r['component']} | {r['depth_band_cm']} | {r['signed_mean_pp']:+.6f} | {r['mae_pp']:.6f} | {r['rmse_pp']:.6f} | {r['max_abs_pp']:.6f} |")
    lines += ['', 'Nx1000→2000→4000 的相邻 IDD 曲线自差按约1.90阶下降，但 total 对 FLUKA 的实测 MAE/RMSE 上升。外推用于估计该固定角度离散的稳定曲线离 FLUKA 多远；若外推误差仍非零，就说明增加深度步本身无法消除这一偏差。误差分区表显示差异集中位置，可用于下一步定位项级来源。','',
        '限制：全局自收敛阶不保证每个深度点同阶；p=2是经典 Richardson 假设，p=1.901是用全局测得阶数作敏感性检查。仅有三个深度层，所有结论都是固定 11×11、Ng=500 条件下的估计。详细数值见 `depth_limit_extrapolation.json`。','']
    (out/'depth_limit_extrapolation.md').write_text('\n'.join(lines))
    print(json.dumps(extrapolations,indent=2))


if __name__=='__main__':main()
