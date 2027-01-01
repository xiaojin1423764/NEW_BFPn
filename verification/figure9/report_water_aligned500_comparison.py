#!/usr/bin/env python3
"""Report archived Water IDD errors and compare direct and projected sigma101."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
import numpy as np

from compare_fresh_water_sigma101 import ROOT, read_fits, stats

ALIGNED = ROOT.parent/'sigma101-water-bone-aligned500-20261230'/'water'
OUT = ROOT/'sigma101_comparison'/'aligned500_water'
FONT = '/usr/share/fonts/truetype/arphic/uming.ttc'
INK, MUTED, BLUE = '#173047', '#425970', '#176591'


def text(fig, x, y, msg, size=12, *, color=INK, ha='left'):
    fig.text(x, y, msg, fontproperties=FontProperties(fname=FONT), fontsize=size,
             color=color, ha=ha, va='center')


def table(fig, edges, top, height, headers, rows):
    for i, row in enumerate([headers, *rows]):
        y = top - i*height
        shade = BLUE if i == 0 else ('#edf4f8' if i % 2 else '#f7f9fc')
        fig.add_artist(plt.Rectangle((edges[0], y-height/2), edges[-1]-edges[0],
                                     height-.002, color=shade, lw=0, transform=fig.transFigure))
        for a,b,value in zip(edges[:-1],edges[1:],row):
            text(fig, (a+b)/2, y, value, 12, color='white' if i==0 else INK, ha='center')


def page(title, subtitle, footer, number):
    fig = plt.figure(figsize=(11.69,8.27), facecolor='white')
    text(fig,.09,.91,title,26)
    text(fig,.09,.85,subtitle,12,color=MUTED)
    fig.add_artist(plt.Line2D([.09,.91],[.805,.805],color='#d5e0e8',lw=1,transform=fig.transFigure))
    text(fig,.09,.06,footer,10,color=MUTED)
    text(fig,.91,.06,str(number),10,color=MUTED,ha='right')
    return fig


def idd_table():
    results = {}
    for cap, beams in ((330,(100,150,200,230,280,320)),(250,(100,150,200,230))):
        for beam in beams:
            case = ROOT/f'cap{cap}'/f'water{beam}'
            assert (case/'gpu/complete.json').exists(), case
            a = np.genfromtxt(case/'analysis/idd.csv', delimiter=',', names=True)
            depth = 60 if beam > 250 else 40
            actual = a['depth_cm'][-1]+.5*np.diff(a['depth_cm'])[-1]
            assert np.isclose(actual,depth), (case,actual)
            g,f = a['GPU_total'],a['FLUKA_total']
            assert all(v.argmax()<len(v)-10 and v[-1]<.8*v.max() for v in (g,f)), case
            d = 100*np.maximum(g,0)/g.max()-100*np.maximum(f,0)/f.max()
            results[cap,beam] = (depth,np.mean(np.abs(d)),np.sqrt(np.mean(d*d)))
    return results


def cross_section_table():
    a = np.genfromtxt(ALIGNED/'sigma101_bins.csv', delimiter=',', names=True)
    energy = 1+(np.arange(500)+.5)*.518
    np.testing.assert_allclose(a['energy_MeV'],energy,rtol=0,atol=1e-11)
    np.testing.assert_array_equal(a['sigma101_cm_inverse'],np.loadtxt(ALIGNED/'primary_sigma101_gpu500_cm_inverse.txt'))
    direct, counts = a['sigma101_cm_inverse'], a['events101']
    refs = read_fits(ROOT)
    ratio = {cap: refs[cap][2] for cap in (250,330)}
    rows = {}
    for lower,upper in ((20.,230.),(10.,247.5)):
        m = (energy>=lower)&(energy<=upper)
        rows[(lower,upper)] = {cap:stats(energy[m],direct[m],ref[m]) for cap,ref in ratio.items()}
    m = (energy>=20)&(energy<=230)
    typical_se = float(np.median(100/np.sqrt(counts[m])))
    return energy,direct,counts,ratio,rows,typical_se


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-page',type=int,required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    idds = idd_table()
    energy,direct,counts,refs,rows,typical_se = cross_section_table()
    serial = {f'{lo:g}–{hi:g} MeV':refs for (lo,hi),refs in rows.items()}
    (OUT/'sigma101_metrics.json').write_text(json.dumps(dict(relative_difference_reference='projected 1000-group table',
        median_direct_relative_poisson_SE_20_to_230_percent=typical_se,windows=serial),indent=2)+'\n')
    with (OUT/'sigma101_pointwise.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['E_MeV','direct_500_cm_inverse','projected_250_cm_inverse','projected_330_cm_inverse','direct_events101'])
        w.writerows(zip(energy,direct,refs[250],refs[330],counts))
    matplotlib.rcParams['pdf.fonttype']=42
    with PdfPages(OUT/'water_idd_and_aligned500_sigma101.pdf') as pdf:
        fig=page('Water 多能级长方体：总 IDD 误差',
                 '两张新 FLUKA 截面表下，GPU 与对应 FLUKA 总 IDD 的比较',
                 'Water | 多能级长方体误差', args.first_page)
        t=[]
        for beam in (100,150,200,230,280,320):
            def cell(cap):
                row=idds.get((cap,beam))
                return '不适用' if row is None else f'{row[1]:.3f} / {row[2]:.3f}'
            t.append([str(beam),f"0–{idds[330,beam][0]}",cell(330),cell(250)])
        table(fig,[.09,.235,.39,.65,.91],.746,.067,
              ['入射能量 (MeV)','深度 (cm)','0–330 MeV 表  MAE / RMSE','0–250 MeV 表  MAE / RMSE'],t)
        text(fig,.09,.255,'归一化：GPU 与 FLUKA 曲线分别除以各自峰值，再乘 100；误差单位为百分点。',11)
        text(fig,.09,.202,'求解设置：论文 T(E)，无弹性 jump；2000 个深度步、500 个能群、11×11 角网格。',11)
        text(fig,.09,.149,'表内使用 1000 群拟合后映射的截面；下一页的 500 群直接统计只作截面对比。',11)
        pdf.savefig(fig); plt.close(fig)
        fig=page('Water 截面对照：500 群直接统计与 1000 群拟合',
                 '统一到 GPU 的 1–260 MeV 网格，共 500 群，每群宽 0.518 MeV',
                 'Water | 初级质子非弹性移除截面', args.first_page+1)
        t=[]
        for (lo,hi),pair in rows.items():
            r=pair[250]
            t.append([f'{lo:g}–{hi:g}',str(r['n']),
                      *[f"{pair[cap]['relative_MAE_percent']:.3f}% / {pair[cap]['relative_RMSE_percent']:.3f}%" for cap in (250,330)]])
        table(fig,[.09,.25,.365,.64,.91],.75,.061,
              ['比较能段 (MeV)','群数','相比 0–250 MeV 拟合表','相比 0–330 MeV 拟合表'],t)
        text(fig,.09,.539,'表内为相对 MAE / RMSE；分母为对应的 1000 群拟合表在 GPU 群上的截面。',11)
        ax=fig.add_axes([.155,.252,.74,.228]); ax.plot(energy,direct,label='500 groups, direct',color=BLUE,lw=.9)
        ax.plot(energy,refs[250],label='1000 groups, 0–250 to 500',color='#a45728',lw=1.2)
        ax.plot(energy,refs[330],label='1000 groups, 0–330 to 500',color='#478958',ls='--',lw=1.1)
        ax.set(xlim=(10,247.5),xlabel='Energy (MeV)',ylabel=r'$\sigma_{101}$ (cm$^{-1}$)')
        ax.grid(alpha=.22); ax.legend(loc='upper right',fontsize=8,ncol=1)
        text(fig,.09,.157,f'直接统计：300 万初级质子，在每群用 101 事件数除以实际路径长度；20–230 MeV 内计数相对标准误中位数 {typical_se:.2f}%。',10.3)
        text(fig,.09,.113,'1000 群表先把每 20 个细箱合并拟合，再映射到 GPU 群。上述差异包含采样和合并拟合的影响。',10.3)
        pdf.savefig(fig); plt.close(fig)
    print(OUT/'water_idd_and_aligned500_sigma101.pdf')
    print(json.dumps(serial,indent=2))


if __name__=='__main__':
    main()
