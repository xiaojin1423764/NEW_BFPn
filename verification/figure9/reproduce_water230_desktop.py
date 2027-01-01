#!/usr/bin/env python3
"""Rebuild the desktop report's Water230 cuboid 11×11 result from raw scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pymupdf
from matplotlib.backends.backend_pdf import PdfPages

from compare_water230_primary_sigma101 import SEEDS, fluka, load
from report_sigma101_material_cases import X, draw, plateau, stats
from report_water230_sigma_t_factorial import emit, start, style, table
from verify_cuboid_baseline import LOCK, ROOT, read_json, sha256, verify


ARCHIVE = ROOT / 'results/water230-primary-sigma101-20261216/angle11'
OUT = ROOT / 'results/water230-desktop-reproduction-20261227'
CONTROL = ROOT.parent / 'sphere/results/water230-ab-geometry-control'
SCORES = ('primary', 'matched_protons')
LABELS = {'primary': 'Primary', 'matched_protons': 'Total'}


def read_table(path):
    return np.genfromtxt(path, names=True, delimiter=',')


def audit_scores(path):
    dose, secondary = (read_table(path / name) for name in
                       ('dose_components_audit.csv', 'secondary_score_partition.csv'))
    for data in dose, secondary:
        np.testing.assert_allclose(data['depth_cm'] - .01, X, atol=1e-11, rtol=0)
    return components(dose['primary_continuous'], secondary['secondary_continuous'])


def components(p, s, total=None):
    return dict(primary=p, secondary=s, matched_protons=p + s if total is None else total)


def control_curves(path):
    d = read_table(path)
    np.testing.assert_allclose(d['depth_cm'], X, atol=1e-11, rtol=0)
    return components(d['primary'], d['total'] - d['primary'], d['total'])


def difference(a, b):
    return {key: float(np.max(np.abs(a[key] - b[key]))) for key in a}


def comparison(model, ref):
    mask, stop = plateau(ref['matched_protons'])
    return {key: dict(global_metrics=stats(model[key], ref[key], np.ones(X.size, dtype=bool)),
                      entrance_metrics=stats(model[key], ref[key], mask), entrance_end_cm=stop,
                      gpu_peak=float(model[key].max()), fluka_peak=float(ref[key].max()),
                      peak_bias_percent=float(100 * (model[key].max() / ref[key].max() - 1)))
            for key in SCORES}


def metric_row(m):
    g, p = m['global_metrics'], m['entrance_metrics']
    return [*(f'{v[f"mae_{unit}"]:.4f} / {v[f"rmse_{unit}"]:.4f}'
              for unit in ('MeV_per_cm', 'pp') for v in (g, p)),
            f'{m["peak_bias_percent"]:+.2f}%']


def report(desktop, out, replay=None):
    verify(read_json(LOCK), ('water230',), (11,), ROOT.parents[2] / 'BFPn_GPU')
    fluka_seeds, references = fluka()
    f = {key: v.mean(axis=0) for key, v in fluka_seeds.items()}
    x, p, s = load(ARCHIVE / 'full', corrected=True)
    for depth in (x, f['depth_cm']):
        np.testing.assert_allclose(depth, X, rtol=0, atol=1e-11)
    model = components(p, s)
    ref = components(f['beam_primary'], f['chart'], f['matched'])
    archived = read_table(ARCHIVE / 'analysis/idd_curves.csv')
    for data, suffix in ((model, 'sigma101'), (ref, 'FLUKA')):
        for key, y in data.items():
            np.testing.assert_array_equal(y, archived[f'{key}_{suffix}'])
    m = comparison(model, ref)
    with pymupdf.open(desktop) as pdf:
        for key, page in zip(SCORES, (13, 12)):
            text = pdf[page - 1].get_text()
            expected = '\n'.join(['Water230 · 11×11', *metric_row(m[key])])
            assert expected in text, (page, expected)
        assert 'primary elastic energy jump' in pdf[14].get_text()

    curves = {'FLUKA': ref, '11x11': model}
    data = {'desktop_pdf': str(desktop), 'desktop_sha256': sha256(desktop),
            'desktop_pages': {'primary': 13, 'matched_protons': 12, 'curves': 15},
            'reference_sha256': references, 'baseline_lock_sha256': sha256(LOCK),
            'archive_run': read_json(ARCHIVE / 'full/run_manifest.json'),
            'desktop_metrics': m, 'control_comparisons': {}}
    parallel_seeds = [CONTROL / 'fluka/cuboid' / str(seed) / 'idd.csv' for seed in SEEDS]
    if all(path.is_file() for path in parallel_seeds):
        seed_curves = [control_curves(path) for path in parallel_seeds]
        parallel = {key: np.mean([v[key] for v in seed_curves], axis=0) for key in ref}
        controls = {'archive': model}
        for key in ('sphere-baseline', 'cuboid-locked'):
            path = CONTROL / 'gpu' / key / 'cuboid/idd.csv'
            if path.is_file():
                controls[key] = control_curves(path)
        data['control_comparisons'] = {name: {ref_name: comparison(gpu, target)
                                              for ref_name, target in (('desktop', ref), ('parallel', parallel))}
                                       for name, gpu in controls.items()}
        data['control_max_bin_difference_from_archive'] = {name: difference(gpu, model)
                                                           for name, gpu in controls.items()}

    if replay:
        assert 'Step 2000, t = 40/40' in (replay / 'run.log').read_text()
        regenerated = audit_scores(replay)
        for key in model:
            np.testing.assert_allclose(regenerated[key], model[key], rtol=1e-8, atol=2e-8)
        data['frozen_solver_replay'] = dict(path=str(replay), metrics=comparison(regenerated, ref),
                                           max_bin_difference_from_archive=difference(regenerated, model))
        for key in SCORES:
            assert metric_row(m[key]) == metric_row(data['frozen_solver_replay']['metrics'][key])
        curves['11x11'] = regenerated

    out.mkdir(parents=True, exist_ok=True)
    arrays = {'depth_cm': X, **{f'{name}_{key}': y for name, c in curves.items() for key, y in c.items()}}
    np.savetxt(out / 'idd_curves.csv', np.column_stack(list(arrays.values())), delimiter=',',
               header=','.join(arrays), comments='')
    with (out / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['gpu_configuration', 'fluka_reference', 'score', 'global_abs_mae_rmse',
                         'entrance_abs_mae_rmse', 'global_normalized_mae_rmse',
                         'entrance_normalized_mae_rmse', 'raw_peak_bias'])
        for name, comparisons in (data['control_comparisons'] or {'archive': {'desktop': m}}).items():
            for target, scores in comparisons.items():
                writer.writerows([name, target, key, *metric_row(score)] for key, score in scores.items())
        if replay:
            writer.writerows(['frozen-replay', 'desktop', key, *metric_row(score)]
                             for key, score in data['frozen_solver_replay']['metrics'].items())
    (out / 'audit.json').write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')

    style()
    with PdfPages(out / 'water230_desktop_cuboid_angle11_reproduction.pdf') as pdf:
        fig = start('Water230 长方体：桌面结果复现', 1, 'Water230 · 2000 / 500 / 11×11')
        fig.text(.075, .82, '逐箱重建 0–40 cm 曲线。原 FLUKA 参考：三组各 200,000 历史，保留原入射角散。', fontsize=11)
        status = ('使用原 GPU 归档；剂量计分和原 FLUKA 数据重算后，逐箱与原曲线一致。' if replay is None else
                  '冻结版 GPU 已从头重算 2000 步；逐箱与原归档比对通过。')
        fig.text(.075, .765, status + '\n下表逐项复现桌面 PDF 第 12、13 页，曲线对应第 15 页。',
                 fontsize=10.5, va='top', linespacing=1.5)
        table(fig.add_axes([.075, .48, .85, .19]),
              ['剂量', '全域绝对', '入口平台绝对', '全域峰归一', '入口平台峰归一', '原峰高偏差'],
              [[LABELS[key], *metric_row(m[key])] for key in SCORES], fs=10)
        fig.text(.075, .426, 'MAE / RMSE：绝对值单位为 MeV/cm/入射质子；峰归一单位为百分点。\n'
                 '初级 σ101、匹配的直接 101 次级源、初级核弹性能量跳跃、实测电子 T(E)。\n'
                 'Total = 初级连续剂量 + 匹配直接 101 次级质子连续剂量；FLUKA 取 BEAMPART + chart。\n'
                 '深度箱：2000 箱，每箱 0.02 cm；入口平台 0–6 cm；各用自身峰值归一。',
                 fontsize=10.5, va='top', linespacing=1.5)
        if 'sphere-baseline' in data['control_comparisons']:
            control = data['control_comparisons']
            fig.text(.075, .265, '误报来源：把球区输运配置放进长方体，并与零角散 FLUKA 对比。\n'
                     '该 GPU 没有启用实测 T(E) 或初级核弹性能量跳跃，且未显式加载原次级截面表。',
                     fontsize=10.5, va='top', linespacing=1.5)
            a = control['sphere-baseline']['parallel']['matched_protons']
            b = control['archive']['parallel']['matched_protons']
            fig.text(.075, .157, f'Total 保持新 FLUKA 参考不变，更换 GPU 配置：峰高偏差 '
                     f'{a["peak_bias_percent"]:+.2f}% → {b["peak_bias_percent"]:+.2f}%；'
                     f'峰归一 MAE/RMSE {metric_row(a)[2]} → {metric_row(b)[2]}。', fontsize=10.5)
        emit(pdf, fig)
        emit(pdf, draw('Water230 cuboid', curves, subtitle='11×11 | Desktop FLUKA reference and locked cuboid physics'))
    print(json.dumps({k: data[k] for k in ('desktop_metrics', 'control_comparisons', 'frozen_solver_replay')
                      if k in data}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('desktop_pdf', type=Path)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    report(args.desktop_pdf.resolve(), args.out.resolve(), args.replay)
