#!/usr/bin/env python3
"""Replay Water230 cuboid 11×11 changing only T(E) to the paper's Eq. (27)."""
import argparse
import csv
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from compare_water230_primary_sigma101 import fluka
from reproduce_water230_desktop import (ARCHIVE, LABELS, SCORES, X, audit_scores,
                                       comparison, components, metric_row)
from report_sigma101_material_cases import normalize
from report_water230_sigma_t_factorial import emit, start, style, table
from verify_cuboid_baseline import LOCK, ROOT, read_json, replay, resolve, sha256, verify


OUT = ROOT / 'results/water230-cuboid-paper-T-angle11-20261227'
EXTERNAL = ROOT.parents[2] / 'BFPn_GPU'
T_FIELDS = ('primary_T_MeV2_cm2_g', 'secondary_T_MeV2_cm2_g')


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def report(out):
    run = out / 'gpu'
    baseline = ARCHIVE / 'full'
    log = (run / 'run.log').read_text()
    assert 'Step 2000, t = 40/40' in log
    assert 'Shared primary and secondary T:' not in log
    audits = [dict(word.split('=', 1) for word in line.split()[1:])
              for line in log.splitlines() if line.startswith('PCG_AUDIT ')]
    assert sorted(a['id'] for a in audits) == ['0', '1']
    for a in audits:
        assert a['grid'] == '11x11' and float(a['max_true_rel']) <= 1e-9
        assert all(int(a[k]) == 0 for k in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'))
    unchanged = ('stopping_faces_audit.csv', 'sigma101_coefficients.csv', 'secondary_kernel_audit.csv')
    for name in unchanged:
        assert sha256(run / name) == sha256(baseline / name), name
    for name, expected_rows in (('joint_birth_ledger.csv', 4000),
                                ('primary_elastic_energy_ledger.csv', 8000)):
        ledger = np.genfromtxt(run / name, names=True, delimiter=',')
        assert len(ledger) == expected_rows and np.isfinite(ledger.view(np.float64)).all(), name
    old_t, new_t = [np.genfromtxt(path / 'straggling_audit.csv', names=True, delimiter=',',
                                 encoding='utf-8', dtype=None) for path in (baseline, run)]
    assert len(new_t) == len(old_t) == 1001
    for k in ('location', 'index', 'energy_MeV'):
        np.testing.assert_array_equal(old_t[k], new_t[k])
    np.testing.assert_array_equal(new_t[T_FIELDS[0]], new_t[T_FIELDS[1]])
    assert np.isfinite(new_t[T_FIELDS[0]]).all() and np.all(new_t[T_FIELDS[0]] > 0)
    assert not np.array_equal(new_t[T_FIELDS[0]], old_t[T_FIELDS[0]])

    seeds, reference_files = fluka()
    f = {key: val.mean(axis=0) for key, val in seeds.items()}
    np.testing.assert_allclose(f['depth_cm'], X, atol=1e-11, rtol=0)
    ref = components(f['beam_primary'], f['chart'], f['matched'])
    curves = {'FLUKA': ref, 'Measured T (desktop)': audit_scores(baseline), 'Paper Eq. (27) T': audit_scores(run)}
    for c in curves.values():
        assert all(len(y) == 2000 and np.isfinite(y).all() and y.max() > 0 for y in c.values())
    scored = {key: comparison(c, ref) for key, c in curves.items() if key != 'FLUKA'}
    with (out / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['T', 'score', 'global_abs_mae_rmse', 'entrance_abs_mae_rmse',
                         'global_normalized_mae_rmse_pp', 'entrance_normalized_mae_rmse_pp', 'raw_peak_bias'])
        writer.writerows([key, LABELS[part], *metric_row(values)] for key, rows in scored.items()
                         for part, values in rows.items())
    arrays = {'depth_cm': X, **{f'{key}_{part}': vec for key, c in zip(('fluka', 'measured_T', 'paper_T'), curves.values())
                               for part, vec in c.items()}}
    np.savetxt(out / 'idd_curves.csv', np.column_stack(list(arrays.values())), delimiter=',',
               header=','.join(arrays), comments='')
    result = {'FLUKA_reference_files': reference_files, 'unchanged_coefficient_audits': list(unchanged),
              'PCG_audits': audits, 'metrics': scored}
    write(out / 'metrics.json', result)

    style()
    with PdfPages(out / 'water230_cuboid_paper_T_vs_desktop_angle11.pdf') as pdf:
        fig = start('Water230 长方体：论文 T(E) 与实测 T(E)', 1, '40 cm · 2000 / 500 / 11×11')
        fig.text(.075, .82, '沿用桌面 GPU 配置，只把初、次级共用的 T(E) 换为论文式 (27)。\n'
                 '保留初级 σ101、直接 101 出生表、初级核弹性能量跳跃，以及桌面原 FLUKA 参考。',
                 fontsize=10.5, va='top', linespacing=1.5)
        rows = [[f'{name} · {LABELS[k]}', *metric_row(item)] for name, scores in scored.items()
                for k, item in scores.items()]
        table(fig.add_axes([.075, .53, .85, .20]),
              ['T(E) / 剂量', '全域绝对', '入口平台绝对', '全域峰归一', '入口平台峰归一', '原峰高偏差'],
              rows, widths=[.255, .145, .145, .155, .155, .145], fs=8.5)
        fig.text(.075, .483, '每格为 MAE / RMSE；绝对单位 MeV/cm/入射质子，峰归一单位百分点。入口平台为 0–6 cm。', fontsize=9)
        ax = fig.add_axes([.14, .13, .72, .29])
        center = old_t['location'] == 'center'
        for label, t in (('Measured T (desktop)', old_t), ('Paper Eq. (27) T', new_t)):
            ax.plot(t['energy_MeV'][center], t[T_FIELDS[0]][center], label=label)
        ax.set(xlabel='Kinetic energy (MeV)', ylabel=r'$T$ (MeV$^2$ cm$^2$/g)')
        ax.legend(fontsize=9); ax.grid(alpha=.25)
        emit(pdf, fig)
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27), sharex=True, layout='constrained')
        fig.suptitle('Water230 cuboid | 2000 / 500 / 11×11 | Eq. (27) T vs measured T')
        for part, row in zip(SCORES, axes):
            for j, ax in enumerate(row):
                for (name, c), color, ls in zip(curves.items(), ('#222222', '#2570a9', '#d04e27'), ('--', '-', '-.')):
                    y = c[part]
                    ax.plot(X, 100 * normalize(y) if j else y, color=color, ls=ls, label=name, lw=1.45)
                ax.set(xlim=(0, 40), xlabel='Depth (cm)', title=f'{LABELS[part]} | '+('Own peak normalized' if j else 'Absolute'),
                       ylabel='Percent of own peak' if j else 'MeV/cm per incident proton')
                ax.grid(alpha=.24)
            row[0].legend(fontsize=8)
        emit(pdf, fig)
    previous_status = read_json(out / 'status.json') if (out / 'status.json').is_file() else {}
    previous_status.pop('error', None)
    write(out / 'status.json', {**previous_status, 'state': 'complete', 'steps': 2000,
                                'postprocess_verified': True})


def main(out):
    lock = read_json(LOCK)
    verify(lock, ('water230',), (11,), EXTERNAL)
    base = lock['cases']['water230']['runs']['11']
    cmd = base['command'][:]
    i = cmd.index('--straggling-table')
    assert cmd.count('--straggling-table') == 1 and '--eq15-straggling' in cmd
    flag, measured_table = cmd[i:i+2]
    assert measured_table.endswith('/zero_path_absolute_T.csv')
    del cmd[i:i+2]
    out.mkdir(parents=True, exist_ok=True)
    run = out / 'gpu'
    if run.exists():
        raise FileExistsError(run)
    status = out / 'status.json'
    write(status, {'state': 'running', 'changed_option': [flag, str(resolve(measured_table.removeprefix('@path:'), EXTERNAL))],
                   'T': 'paper Eq. (27), solver-generated centers and faces'})
    t0 = time.monotonic()
    try:
        replay(dict(base, command=cmd), EXTERNAL, run)
        report(out)
    except Exception as err:
        write(status, {'state': 'failed', 'error': repr(err)})
        raise
    write(status, {'state': 'complete', 'steps': 2000, 'elapsed_seconds': time.monotonic()-t0})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--report', action='store_true', help='verify and report a completed solve')
    args = p.parse_args()
    (report if args.report else main)(args.out.resolve())
