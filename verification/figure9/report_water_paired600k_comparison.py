#!/usr/bin/env python3
"""Generate the paired Water sigma101 calibration appendix."""
import json
from pathlib import Path

import numpy as np

from report_water_aligned500_comparison import page, table, text, plt

RESULTS = Path(__file__).resolve().parent/'results'
OLD = RESULTS/'sigma101-water-bone-aligned500-20261230'/'water'
NEW = RESULTS/'sigma101-water-aligned500-paired600k-20261230'/'water'


def main():
    old, new = [np.genfromtxt(p/'sigma101_bins.csv', delimiter=',', names=True) for p in (OLD,NEW)]
    energy=old['energy_MeV']; np.testing.assert_array_equal(energy,new['energy_MeV'])
    a,b=(v['sigma101_cm_inverse'] for v in (old,new)); d=b-a
    good=old['events101']>0
    np.testing.assert_array_equal(good,a>0)
    assert len(energy)==500 and np.count_nonzero(~good)==5
    mid=(energy>=20)&(energy<=230)
    paired=json.loads((NEW/'paired_300k_600k_comparison.json').read_text())
    event=paired['total_events_101']; se=paired['median_bin_counting_relative_SE_percent']
    def pair(values):
        return float(np.abs(values).mean()),float(np.sqrt(np.mean(values**2)))
    def row(title, mask, relative):
        abs_display=' / '.join(f'{x:.3e}' for x in pair(d[mask]))
        rel_display=' / '.join(f'{x:.3f}%' for x in pair(100*d[mask]/a[mask])) if relative else '不计算'
        return [title,str(np.count_nonzero(mask)),abs_display,rel_display]
    erel=100*d[good]/a[good]; imax=np.argmax(abs(erel)); emax=energy[good][imax]
    near=np.argmin(abs(energy-230)); local=100*d[near]/a[near]
    plt.rcParams['pdf.fonttype']=42
    fig=page('Water 截面：每次 30 万与 60 万粒子的对照',
             '同一套 GPU 能群边界：1–260 MeV、500 群；每群宽 0.518 MeV',
             'Water | 初级质子非弹性移除截面',32)
    table(fig,[.09,.34,.435,.676,.91],.755,.065,
          ['比较范围 (MeV)','群数','绝对 MAE / RMSE (cm^(-1))','相对 MAE / RMSE'],
          [row('1–260，全部',np.ones(len(energy),dtype=bool),False),
           row('1–260，排除旧表零计数群',good,True),row('20–230',mid,True)])
    text(fig,.09,.501,'相对差异 = (新表 - 旧表) / 旧表；各群等权。旧表有 5 个零计数群，不作相对差异统计。',11)
    text(fig,.09,.447,f'保留的低能群仍有计数很少的情况，例如 {emax:.3f} MeV 群旧表仅 1 次事件，相对变化 {erel[imax]:.2f}%。',11)
    text(fig,.09,.393,f'最接近 230 MeV 入射中心的 {energy[near]:.3f} MeV 群，新表比旧表低 {abs(local):.2f}%。',11)
    text(fig,.09,.302,f"总初级历史 300 万 → 600 万；记录到的 ICODE 101 事件 {event['300000']:,} → {event['600000']:,} 次。",11)
    text(fig,.09,.249,f"20–230 MeV 单群计数相对标准误的中位数：{se['300000']:.2f}% → {se['600000']:.2f}%。",11)
    text(fig,.09,.195,'两版复用每组各自的随机种子，历史有重叠，不作为两份独立样本合并。',11)
    text(fig,.09,.142,'这里比较的是截面表；表间差异不能直接当作 IDD 对 FLUKA 的误差。',11)
    dest=NEW/'water_sigma101_paired_300k_600k_appendix.pdf'
    fig.savefig(dest); plt.close(fig)
    print(dest)


if __name__=='__main__':
    main()
