#!/usr/bin/env python3
"""Render the archived cuboid jump error comparison as one appendix page."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from report_water_aligned500_comparison import page, table, text

RESULTS = Path(__file__).resolve().parent/'results'
SOURCE = RESULTS/'material-baseline-jump-angle21-20261229'


def read(path):
    return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--page',type=int,required=True)
    a=p.parse_args()
    angle=read(SOURCE/'baseline_jump_angle11_vs_21_four_case_metrics.json')
    on_off=read(RESULTS/'material-baseline-jump-20261228'/'water100_bone230_bone100_jump_on_off_metrics.json')
    w230=read(RESULTS/'water230-locked-baseline-jump-20261228'/'analysis/water230_jump_on_off_metrics.json')
    rows=[]
    for name,label in [('water100','Water100'),('water230','Water230'),('bone100','Bone100'),('bone230','Bone230')]:
        for quantity,cn in [('Primary','初级'),('Total','总计')]:
            if name=='water230':
                comparison=w230['scores'][quantity]
                off,on=([comparison[f'GPU {mode}']['normalized_pp'][k] for k in ('mae','rmse')]
                        for mode in ('no jump','with jump'))
            else:
                comparison=on_off[name]['scores'][quantity]
                off,on=(comparison[mode]['norm_mae_rmse_pp'] for mode in ('off','on'))
            result=angle[name][quantity]
            pair=lambda n: [result[n]['normalized_MAE_pp'],result[n]['normalized_RMSE_pp']]
            np.testing.assert_allclose(on,pair('angle11'),rtol=0,atol=1e-12)
            if quantity=='Total':
                assert all(np.array(pair('angle21'))>np.array(on))
            rows.append([label,cn,*[f'{m:.3f} / {r:.3f}' for m,r in (off,on,pair('angle21'))]])
    plt.rcParams['pdf.fonttype']=42
    fig=page('长方体：开关弹性能量跳跃项的 IDD 误差',
             'Water100、Water230、Bone100、Bone230 与对应的 FLUKA 参考曲线比较',
             '长方体 | 初级核弹性能量跳跃项',a.page)
    table(fig,[.09,.228,.34,.53,.72,.91],.751,.053,
          ['材料与能量','计分','11×11，关 jump','11×11，开 jump','21×21，开 jump'],rows)
    text(fig,.09,.266,'各列为 MAE / RMSE，单位为百分点；曲线各自峰归 1 后在 0–40 cm 上计算。',11)
    text(fig,.09,.213,'沿用当时的截面和次级源、论文 T(E)、2000 深度步和 500 输运能群；未使用新直统计表。',11)
    text(fig,.09,.160,'总 IDD = 初级连续剂量 + 匹配次级质子的连续剂量；FLUKA 采用对应的粒子筛选。',11)
    text(fig,.09,.107,'开 jump 后从 11×11 加密到 21×21，四个 case 的总 IDD MAE 和 RMSE 均上升。',11)
    result=SOURCE/'desktop_jump_error_appendix.pdf'
    fig.savefig(result)
    print(result)


if __name__=='__main__':
    main()
