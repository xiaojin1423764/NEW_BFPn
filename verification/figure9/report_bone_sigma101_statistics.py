#!/usr/bin/env python3
"""Compare the four Bone sigma101 tables using the Water report's definitions."""
import csv
import json

import numpy as np

from compare_fresh_water_sigma101 import stats
from report_water_aligned500_comparison import page, table, text, plt
from report_water_sigma101_five_comparisons import LABELS, slowing_down_path
from run_aligned_sigma101_calibration import OUT as ALIGNED, BEAMS, CENTERS, EDGES, digest
from run_bone_sigma101_statistics import BATCHES, OUT, PAIRS


REFERENCE = '300k_12pairs'
STOPPING = ALIGNED/'cuboid_angle11/bone230/gpu/stopping_faces_audit.csv'


def load(tag, histories, pairs):
    root = OUT/tag/'bone'
    path = root/'sigma101_bins.csv'
    m = json.loads((root/'manifest.json').read_text())
    assert m['material'] == 'bone' and m['density_g_cm3'] == 1.757
    assert m['energy_edges_MeV'] == [1,260] and m['energy_groups'] == 500
    assert m['histories_per_run'] == histories and m['total_histories'] == histories*2*pairs
    assert len(m['runs']) == 2*pairs and m['calibration_beams_MeV'] == list(BEAMS)
    a = np.genfromtxt(path, delimiter=',', names=True)
    for k, values in (('energy_MeV',CENTERS),('E_low_MeV',EDGES[:-1]),('E_high_MeV',EDGES[1:])):
        np.testing.assert_array_equal(a[k], values)
    assert a['events101'].sum() == m['total_101'] and np.all(a['weighted_path_cm'] > 0)
    coeff = root/'primary_sigma101_gpu500_cm_inverse.txt'
    assert digest(coeff) == m['table_sha256']
    np.testing.assert_array_equal(a['sigma101_cm_inverse'], np.loadtxt(coeff))
    np.testing.assert_array_equal(a['events101'] > 0, a['sigma101_cm_inverse'] > 0)
    return a, m, path


def main():
    cases = {REFERENCE: load(REFERENCE,300_000,12)}
    cases.update({k:load(k,h,12*factor) for k,(h,factor,_) in BATCHES.items()})
    ref, ref_meta, _ = cases[REFERENCE]
    full_runs = cases['300k_24pairs'][1]['runs']
    for beam,pairs in zip(BEAMS,PAIRS):
        runs = sorted(k for k in full_runs if k.split('/')[2] == str(beam))
        assert len(runs) == 4*pairs
        assert {k:v for k,v in ref_meta['runs'].items() if k.split('/')[2] == str(beam)} == {
            k:full_runs[k] for k in runs[:2*pairs]}
    for k in ('600k_12pairs','1200k_12pairs'):
        assert not set(cases[k][1]['runs']) & set(full_runs)

    s = np.genfromtxt(STOPPING, delimiter=',', names=True)
    np.testing.assert_allclose(s['energy_MeV'], EDGES, rtol=0, atol=1e-11)
    stopping = s['primary_stopping_MeV_per_cm']
    assert np.all(np.isfinite(stopping) & (stopping>0))
    path_weights = {f'1_to_{hi}_MeV':slowing_down_path(EDGES, stopping, 1, hi) for hi in (8,20)}
    rate = ref['sigma101_cm_inverse']
    windows = {'20_to_250_MeV':(CENTERS>=20)&(CENTERS<=250), '1_to_250_MeV':CENTERS<=250}
    results = {}
    labels = {REFERENCE:'30 万 / 种子，12 组 × 2 种子', **LABELS}
    columns = [EDGES[:-1],EDGES[1:],CENTERS]
    header = ['E_low_MeV','E_high_MeV','energy_MeV']
    rows = []
    for key,(a,m,p) in cases.items():
        delta = a['sigma101_cm_inverse'] - rate
        eligible = (rate>0) & (a['events101']>0)
        rel = np.divide(100*delta,rate,out=np.full(rate.shape,np.nan),where=eligible)
        errors = {w:stats(CENTERS[q],a['sigma101_cm_inverse'][q],rate[q])
                  for w,window in windows.items() if (q := eligible & window).any()}
        weighted = {w:float(100*np.abs(delta)@path) for w,path in path_weights.items()}
        results[key] = dict(input_csv=str(p),input_sha256=digest(p),histories=m['total_histories'],
            zero_centers_MeV=CENTERS[a['events101']==0].tolist(),
            excluded_either_zero_centers_MeV=CENTERS[~eligible].tolist(),
            relative_metrics=errors,path_weighted_removal_difference_upper_bound_pp=weighted)
        rows.append([labels[key]+('（参考）' if key==REFERENCE else ''),str(m['total_histories']//10_000)+' 万',
                     *(f"{v['relative_MAE_percent']:.2f}% / {v['relative_RMSE_percent']:.2f}%（{v['n']} 群）" for v in errors.values()),
                     *(f'{v:.5f}' for v in weighted.values())])
        columns += [a['events101'],a['weighted_path_cm'],a['sigma101_cm_inverse'],rel]
        header += [f'{key}_{field}' for field in ('events101','path_cm','sigma_cm_inverse','relative_difference_percent')]
    (OUT/'metrics.json').write_text(json.dumps(dict(reference=REFERENCE,results=results,
        relative_rule='Unweighted relative error over groups selected by their center; omit groups with zero events in either table.',
        weighted_rule='100 * integral |sigma_table - sigma_reference| dE / S_Bone(E); include zero estimates.',
        stopping_file=str(STOPPING),stopping_sha256=digest(STOPPING),
        slowing_down_length_cm={w:float(v.sum()) for w,v in path_weights.items()}),indent=2,allow_nan=False)+'\n')
    np.savetxt(OUT/'pointwise.csv',np.column_stack(columns),delimiter=',',comments='',header=','.join(header))
    headers = ['对比表','总入射数','20–250 MeV\n相对 MAE / RMSE','1–250 MeV\n相对 MAE / RMSE',
               '1–8 MeV (pp)','1–20 MeV (pp)']
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow([h.replace('\n',' ') for h in headers])
        writer.writerows(rows)
    plt.rcParams['pdf.fonttype'] = 42
    fig = page('Bone 截面：不同样本量的逐群对照',
               'Bone 密度：1.757 g/cm³；统一网格：1–260 MeV、500 群、每群 0.518 MeV',
               'Bone | 初级质子非弹性移除截面',1)
    table(fig,[.038,.291,.376,.551,.740,.852,.962],.753,.063,headers,rows)
    text(fig,.070,.450,'右两列：路径加权的绝对移除差',13)
    text(fig,.51,.407,
         r'$A(E_a,E_b)=100\int_{E_a}^{E_b}\frac{|\sigma_{101,\mathrm{table}}(E)-\sigma_{101,\mathrm{ref}}(E)|}{S(E)}\,\mathrm{d}E'
         r'=100\sum_g|\sigma_{101,g}^{\mathrm{table}}-\sigma_{101,g}^{\mathrm{ref}}|\,\Delta\ell_g$',14,ha='center')
    notes = [
        r'$S(E)=-\mathrm{d}E/\mathrm{d}\ell$ 是 Bone230 求解采用的停止本领；$\Delta\ell_g$ 是能群落在所选区间内的减速路径长度。',
        '路径加权计算纳入零计数群；在连续减速估算下，结果为移除概率差的上界（百分点）。',
        '相对 MAE / RMSE 按群中心选区间、逐群等权；参考表或对比表任一方计数为零即剔除。',
        '参考表从 30 万、24 组版在每个入射能量取一半种子对，汇总碰撞数和实际路径长度后相除。两表共享一半样本。',
        '入射动能：24、75、140、200、268 MeV；每组使用 2 个种子。60 万和 120 万表与参考表使用独立种子。',
        '四张表均用 FLUKA 在 500 群直接统计。同一群的截面等于初级 ICODE 101 碰撞数除以该群内初级实际总路径。',
    ]
    for i, note in enumerate(notes):
        text(fig,.070,.354-i*.043,note,10)
    pdf = OUT/'bone_sigma101_statistics.pdf'
    fig.savefig(pdf)
    plt.close(fig)
    for row in rows:
        print(' | '.join(row))
    print(pdf)


if __name__ == '__main__':
    main()
