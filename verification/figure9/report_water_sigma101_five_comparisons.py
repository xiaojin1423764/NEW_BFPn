#!/usr/bin/env python3
"""Compare five Water sigma101 tables on the 500-group transport grid and draw an appendix."""
import argparse
import json

import numpy as np

from compare_fresh_water_sigma101 import ROOT as FRESH, stats
from compare_water_sigma101_aligned_four_batches import OUT, TABLES
from compare_water_sigma101_more_histories import load
from report_water_aligned500_comparison import page, table, text, plt
from verify_cuboid_baseline import sha256

TITLE = 'Water 截面：五组统计结果的逐群对照'
LABELS = {
    '300k_24pairs': '30 万 / 种子，24 组 × 2 种子',
    '600k_5pairs': '60 万 / 种子，5 组 × 2 种子',
    '600k_12pairs': '60 万 / 种子，12 组 × 2 种子',
    '1200k_12pairs': '120 万 / 种子，12 组 × 2 种子',
    'projected_330': '0–330 MeV：1000 群 → 500 群',
    'projected_250': '0–250 MeV：1000 群 → 500 群',
}


def projected(cap, lo, hi, e):
    folder = FRESH/f'cap{cap}'/'input'
    m = json.loads((folder/'sigma101_manifest.json').read_text())
    assert m['cap_MeV'] == cap and m['calibration_bins'] == 1000
    p = FRESH/m['gpu_tables']['260.0']['path']
    assert sha256(p) == m['gpu_tables']['260.0']['sha256']
    fine = np.genfromtxt(folder/'sigma101_fine_0_to_cap.csv',delimiter=',',names=True)
    pooled = np.genfromtxt(folder/'sigma101_fit_bins.csv',delimiter=',',names=True)
    edges = np.linspace(0,cap,1001)
    np.testing.assert_allclose(fine['energy_MeV'],(edges[:-1]+edges[1:])/2,rtol=0,atol=1e-11)
    fit = np.interp(fine['energy_MeV'],(pooled['E_low_MeV']+pooled['E_high_MeV'])/2,pooled['sigma101_cm_inverse'])
    np.testing.assert_allclose(fit,fine['fitted_sigma101_cm_inverse'],rtol=1e-14,atol=0)
    overlap = np.maximum(0,np.minimum(hi[:,None],edges[1:])-np.maximum(lo[:,None],edges[:-1]))
    path = overlap*(fine['track_cm']/(cap/1000.))
    length = path.sum(axis=1)
    values = np.divide(path@fit,length,out=np.interp(e,fine['energy_MeV'],fit),where=length>0)
    np.testing.assert_allclose(values,np.loadtxt(p),rtol=1e-14,atol=0)
    return values, p, m['FLUKA_histories']


def slowing_down_path(edges, stopping, lower, upper):
    left = np.maximum(edges[:-1],lower)
    right = np.minimum(edges[1:],upper)
    use = right>left
    s_left = np.interp(left[use],edges,stopping)
    s_right = np.interp(right[use],edges,stopping)
    rel = (s_right-s_left)/s_left
    weights = np.zeros_like(left)
    weights[use] = (right[use]-left[use])/s_left * np.divide(
        np.log1p(rel),rel,out=np.ones_like(rel),where=rel!=0)
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--page-number',type=int,required=True)
    parser.add_argument('--use-600k-12pairs',action='store_true')
    args = parser.parse_args()
    tables = {k:v for k,v in TABLES.items()}
    if args.use_600k_12pairs:
        tables = {('600k_12pairs' if k=='600k_5pairs' else k):
                  (('sigma101-water-1-260-600k-12pairs-20261230',260,600_000,14_400_000)
                   if k=='600k_5pairs' else v) for k,v in tables.items()}
    ref, ref_file = load(*TABLES['300k_12pairs'])
    lo,hi,e,rate = (ref[k] for k in ('E_low_MeV','E_high_MeV','energy_MeV','sigma101_cm_inverse'))
    positive = ref['events101']>0
    np.testing.assert_array_equal(positive,rate>0)
    masks = {'20_to_250_MeV':positive & (e>=20) & (e<=250),
             '1_to_250_MeV':positive & (e>=1) & (e<=250)}
    inputs = {}
    eligible = {}
    zero_filter = {}
    for name in list(tables)[1:]:
        a,p = load(*tables[name])
        for k in ('E_low_MeV','E_high_MeV','energy_MeV'):
            np.testing.assert_array_equal(a[k],ref[k])
        inputs[name] = a['sigma101_cm_inverse'],p,tables[name][-1]
        eligible[name] = positive & (a['events101']>0)
        zero_filter[name] = '双方去零'
    for cap in (330,250):
        name = f'projected_{cap}'
        inputs[name] = projected(cap,lo,hi,e)
        eligible[name] = positive
        zero_filter[name] = '参考表去零'

    metrics = {k:{w:stats(e[mask],a[mask],rate[mask]) for w,mask in
                  ((w,m & eligible[k]) for w,m in masks.items())} for k,(a,_,_) in inputs.items()}
    stopping_file = FRESH/'cap250/water230/gpu/stopping_faces_audit.csv'
    stopping = np.genfromtxt(stopping_file,delimiter=',',names=True)
    edges, s = stopping['energy_MeV'], stopping['primary_stopping_MeV_per_cm']
    np.testing.assert_allclose(edges[:-1],lo,rtol=0,atol=1e-11)
    np.testing.assert_allclose(edges[1:],hi,rtol=0,atol=1e-11)
    assert np.all(np.isfinite(s) & (s>0))
    paths = {f'1_to_{end}_MeV':slowing_down_path(edges,s,1,end) for end in (8,20)}
    weighted = {k:{w:float(100*(np.abs(value-rate)@path)) for w,path in paths.items()}
                for k,(value,_,_) in inputs.items()}
    old = json.loads((OUT/'four_batches_metrics.json').read_text())
    for name,windows in old['metrics'].items():
        if name in metrics:
            assert windows['20_to_250_MeV'] == metrics[name]['20_to_250_MeV']
    zero = e[~positive]
    padding = int(np.count_nonzero(lo>=250))
    metadata = dict(reference=str(ref_file),reference_sha256=sha256(ref_file),
        reference_zero_centers_MeV=zero.tolist(),window_bin_counts={w:int(mask.sum()) for w,mask in masks.items()},
        excluded_zero_centers_MeV_by_table={k:e[~m].tolist() for k,m in eligible.items()},
        zero_count_filter_by_table=zero_filter,
        fit250_padding_bins=padding,comparison_grid='1–260 MeV, 500 groups, 0.518 MeV per bin; windows by bin center.',
        inputs={k:dict(path=str(p),sha256=sha256(p),total_histories=n) for k,(_,p,n) in inputs.items()},metrics=metrics,
        path_weighted_removal=dict(stopping_faces_file=str(stopping_file),stopping_sha256=sha256(stopping_file),
            definition='100 * integral |sigma_table - sigma_reference| / S(E) dE; include zero estimates without division by the reference.',
            integration='Piecewise constant sigma, piecewise linear S between energy faces, integrate partially overlapped groups.',
            range_cm_by_window={w:float(path.sum()) for w,path in paths.items()},absolute_difference_upper_bound_pp=weighted))
    (OUT/'five_comparisons_metrics.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')

    columns = [lo,hi,e,ref['events101'],rate]
    header = ['E_low_MeV','E_high_MeV','energy_MeV','reference_events','reference_sigma_cm_inverse']
    for k,(value,_,_) in inputs.items():
        columns.extend([value,np.divide(100*(value-rate),rate,out=np.full(rate.shape,np.nan),where=eligible[k])])
        header.extend([k+'_sigma_cm_inverse',k+'_relative_difference_percent'])
    np.savetxt(OUT/'five_comparisons_pointwise.csv',np.column_stack(columns),delimiter=',',comments='',header=','.join(header))

    def error_cell(m):
        return f'{m["relative_MAE_percent"]:.2f}% / {m["relative_RMSE_percent"]:.2f}%'

    plt.rcParams['pdf.fonttype'] = 42
    fig = page(TITLE,'统一网格：1–260 MeV、500 群、每群 0.518 MeV；参考：30 万 / 种子，12 组 × 2 种子',
               'Water | 初级质子非弹性移除截面',args.page_number)
    rows = [[LABELS[k],f'{n/10_000:g} 万',zero_filter[k],*(error_cell(m) for m in metrics[k].values()),
             *(f'{value:.5f}' for value in weighted[k].values())]
            for k,(_,_,n) in inputs.items()]
    first,second = (np.count_nonzero(m) for m in masks.values())
    assert all(tuple(m['n'] for m in windows.values()) == (first,second) for windows in metrics.values())
    table(fig,[.040,.266,.342,.448,.577,.731,.844,.961],.769,.046,
          ['对比表','总入射数','零计数筛选',f'20–250 MeV\n（{first} 群）',
           f'1–250 MeV\n（{second} 群）','1–8 MeV (pp)','1–20 MeV (pp)'],rows)
    text(fig,.075,.485,'右两列：路径加权的绝对移除差',12)
    text(fig,.53,.449,
         r'$A(E_a,E_b)=100\int_{E_a}^{E_b}\frac{|\sigma_{101,\mathrm{table}}(E)-\sigma_{101,\mathrm{ref}}(E)|}{S(E)}\,\mathrm{d}E'
         r'=100\sum_g |\sigma_{101,g}^{\mathrm{table}}-\sigma_{101,g}^{\mathrm{ref}}|\,\Delta\ell_g$',14,ha='center')
    text(fig,.075,.414,
         r'$S(E)=-\mathrm{d}E/\mathrm{d}\ell$ 为 GPU 使用的水停止本领；$\Delta\ell_g$ 是能群与所选区间重叠部分的 $\int \mathrm{d}E/S(E)$。',10)
    text(fig,.075,.394,'不除以参考截面，零计数群按表内数值纳入。在连续减速估算下，结果是移除概率差上界（百分点），不是 IDD 误差。',10)
    example = np.flatnonzero(np.isclose(e,5.403)).item()
    wide = masks['1_to_250_MeV']
    low = wide & (e<8)
    for cap in (250,330):
        value = inputs[f'projected_{cap}'][0]
        relative = (value[wide]-rate[wide])/rate[wide]
        assert np.sum(relative[e[wide]<8]**2)/np.sum(relative**2) > .9999
    unit = r'$\mathrm{cm}^{-1}$'
    direct_shares = []
    for k in list(tables)[1:]:
        mask = wide & eligible[k]
        relative = (inputs[k][0][mask]-rate[mask])/rate[mask]
        share = np.sum(relative[e[mask]<8]**2)/np.sum(relative**2)
        direct_shares.append(f'{share:.1%}')
    largest = inputs['1200k_12pairs'][0][example]/rate[example]
    smallest_count = ref['events101'][masks['20_to_250_MeV']].min()
    notes = [
        '20–250 和 1–250 MeV 两列为相对 MAE / RMSE：先逐群算 100 ×（对比截面 - 参考截面）/ 参考截面，再等权汇总。',
        '双方去零：在同一群内，参考表或对比表任一方为零计数就排除。能区按群中心选择。',
        f'三张对比表的零计数群均包含在参考表的 {len(zero)} 群内（{"、".join(f"{v:.3f}" for v in zero)} MeV）。',
        '1000 群表每 20 个细群合并一次，线性插值后，再按实际路径长度加权映射到 500 群。',
        '1–250 MeV 统计不纳入群中心高于 250 MeV 的群（0–250 MeV 拟合表在这段沿用末端截面）。',
        '参考表由 30 万、24 组版每个入射能量内的一半种子对重汇总，两张表共享一半样本。',
        '前三组直接在 500 群统计，整段误差主要由低能少计数群拉高，未经过合箱插值。',
        f'从 20–250 扩到 1–250 MeV，去零后增加 {second-first} 个低能群；低于 8 MeV 的 {low.sum()} 群，',
        f'依次贡献前三组相对平方误差的 {"、".join(direct_shares)}，因此 RMSE 比 MAE 涨得更明显。',
        f'低能端参考截面很小：5.403 MeV 群仅 {ref["events101"][example]:g} 次事件，截面为 {rate[example]:.2e} {unit}；去零仍保留此群。',
        f'该群 120 万表截面约为参考值的 {largest:.0f} 倍（相对差约 {100*(largest-1):+.0f}%）；20–250 MeV 内参考每群至少 {smallest_count:g} 次碰撞。',
        f'0–250 MeV 表：按 5.0 MeV 合箱，插值把高一箱的截面带到低能端；该群为 {inputs["projected_250"][0][example]:.2e} {unit}。',
        f'0–330 MeV 表：按 6.6 MeV 合箱，低能上升段也被抹宽；该群为 {inputs["projected_330"][0][example]:.2e} {unit}。',
        f'两表在该群的相对差异均超过 17000%；对每张表，低于 8 MeV 的 {low.sum()} 群贡献超过 99.99% 的相对平方误差。',
    ]
    for i,note in enumerate(notes):
        text(fig,.075,.363-i*.0198,note,9.7)
    pdf = OUT/'water_sigma101_five_comparisons.pdf'
    fig.savefig(pdf)
    plt.close(fig)
    print(pdf)
    for k,m in metrics.items():
        print(k,*(error_cell(v) for v in m.values()),*(f'{v:.5f} pp' for v in weighted[k].values()))


if __name__ == '__main__':
    main()
