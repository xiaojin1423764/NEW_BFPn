"""Fresh complete Water230 run using the validated nonuniform PCG binary.

Smoke checks, source conservation, full 2000-step run, metrics and PDF are
executed in one pipeline. Existing baselines are never overwritten.
"""
import json
import os
from pathlib import Path
import shutil
import threading
import time

import numpy as np

import run_nonuniform_full_model as full
from run_low_energy_stopping_audit import ROOT, digest, write
from verify_nonuniform_primary_accuracy import OUT as VERIFIED, SOURCE
from verify_nonuniform_full_source import validate
from analyze_water_dst import normalized, crossing

OUT = ROOT/'water230_nonuniform_full_verified'


def progress(stop):
    while not stop.wait(20):
        folder = OUT/'n41_alpha3'
        path = folder/'dose_components_audit.csv'
        lines = path.read_text().splitlines()[1:] if path.exists() else []
        complete_lines = [line for line in lines if len(line.split(',')) == 8]
        depth = float(complete_lines[-1].split(',')[0]) if complete_lines else 0.
        write(OUT/'progress.json', {'complete': False, 'depth_cm': depth,
                                   'percent': 100*depth/40, 'updated_unix': time.time()})
        print(f'Full-run flushed depth {depth:.2f}/40 cm ({100*depth/40:.1f}%)', flush=True)


def analyze(folder):
    reference = ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous'
    p = np.loadtxt(reference/'water_230_idd_primary_output.txt')
    s = np.loadtxt(reference/'water_230_idd_secondary_difference.txt')
    d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    assert len(d) == 2000
    x = d['depth_cm']
    table_manifest = json.loads((folder/'run_manifest.json').read_text())
    table = np.loadtxt(table_manifest['stopping_table'], delimiter=',', skiprows=1)
    faces = np.genfromtxt(folder/'stopping_faces_audit.csv', delimiter=',', names=True)
    assert len(faces) == 501
    np.testing.assert_allclose(faces['primary_stopping_MeV_per_cm'],
                               np.interp(faces['energy_MeV'], table[:, 0], table[:, 1]),
                               atol=1e-11, rtol=1e-13)
    np.testing.assert_array_equal(faces['primary_stopping_MeV_per_cm'], faces['secondary_stopping_MeV_per_cm'])
    raw_total = d['primary_material']+d['secondary_material']
    definitions = [('primary', d['primary_continuous'], p[:, 0], p[:, 1]),
                   ('total', raw_total, s[:, 0], s[:, 3]),
                   ('primary_material', d['primary_material'], p[:, 0], p[:, 1])]
    rows, plotted = [], {}
    for name, raw, fx, fy in definitions:
        y, refy = normalized(raw), normalized(fy)
        ref = np.interp(x, fx, refy)
        error = 100*(y-ref)
        mask = (x > 0)&(x < min(6., crossing(fx, refy, .5, distal=False)))&(ref > .1)
        rows.append({'component': name, 'peak_raw': float(raw.max()),
                     'peak_depth_cm': float(x[raw.argmax()]),
                     'plateau_mae_pp': float(abs(error[mask]).mean()),
                     'plateau_rmse_pp': float(np.sqrt(np.mean(error[mask]**2))),
                     'full_mae_pp': float(abs(error).mean()),
                     'full_rmse_pp': float(np.sqrt(np.mean(error**2))),
                     'delta_r80_mm': float(10*(crossing(x, y, .8)-crossing(fx, refy, .8))),
                     'raw_minimum_percent_peak': float(100*raw.min()/raw.max())})
        plotted[name] = (y, ref, error)
    # Keep pri/sec additive by sharing each model/reference's total peak.
    # The reference secondary is a total-minus-primary difference, not a
    # separately scored transport generation.
    ref_total_raw = s[:, 1]+np.interp(s[:, 0], p[:, 0], p[:, 1])
    shared = []
    for name, raw, fx, fy in (('primary_material', d['primary_material'], p[:, 0], p[:, 1]),
                              ('secondary', d['secondary_material'], s[:, 0], s[:, 1])):
        error = 100*(raw/raw_total.max()-np.interp(x, fx, fy/ref_total_raw.max()))
        shared.append({'component': name, 'full_mae_pp_total_peak': float(abs(error).mean()),
                       'full_rmse_pp_total_peak': float(np.sqrt(np.mean(error**2)))})
    import csv
    for name, data in (('metrics', rows), ('common_total_peak_metrics', shared)):
        with (OUT/f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    np.savetxt(OUT/'raw_components.csv', np.column_stack((x, d['primary_material'],
                d['primary_continuous'], d['secondary_material'], raw_total)), delimiter=',',
                header='depth_cm,primary_material,primary_continuous,secondary_material,total', comments='')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(OUT/'full_comparison.pdf') as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
        for col, name in enumerate(('primary', 'total')):
            y, ref, error = plotted[name]
            axes[0, col].plot(x, ref, 'k--', label='FLUKA')
            axes[0, col].plot(x, y, label='Nonuniform PCG 41, alpha=3')
            axes[0, col].set(title=name, ylabel='Peak-normalized IDD', xlim=(0, 40))
            axes[1, col].plot(x, error)
            axes[1, col].set(title=name+' residual', ylabel='Error (pp)', xlim=(0, 40))
        for ax in axes.ravel():
            ax.set_xlabel('Depth (cm)'); ax.grid(alpha=.25)
        for ax in axes[0]:
            ax.legend(fontsize=8)
        pdf.savefig(fig); fig.savefig(OUT/'full_comparison.png', dpi=140); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
        axes[0].plot(x, d['primary_material']/raw_total.max(), label='Primary material')
        axes[0].plot(x, d['secondary_material']/raw_total.max(), label='Secondary')
        axes[0].plot(x, raw_total/raw_total.max(), label='Total')
        axes[0].set(title='Additive components, shared total-peak scale', xlim=(0, 40))
        for name in ('primary', 'total'):
            axes[1].plot(x, plotted[name][2], label=name)
        axes[1].set(title='Entrance plateau residuals', xlim=(0, 6), ylabel='Error (pp)')
        for ax in axes:
            ax.set_xlabel('Depth (cm)'); ax.grid(alpha=.25); ax.legend(fontsize=8)
        pdf.savefig(fig); plt.close(fig)
    old = ROOT/'water230_nonuniform_full_angle41/n41_alpha3/dose_components_audit.csv'
    olddata = np.genfromtxt(old, delimiter=',', names=True)
    regression = {k: float(abs(d[k]-olddata[k]).max()) for k in d.dtype.names}
    # Compare with history, but report any differences instead of silently
    # treating history as the new experiment.
    summary = {'complete': True, 'metrics': rows, 'common_total_peak_metrics': shared,
               'historical_full_run_max_absolute_differences': regression,
               'full_run_status': json.loads((folder/'status.json').read_text()),
               'source_validation_sha256': digest(OUT/'source_validation.json'),
               'dose_sha256': digest(folder/'dose_components_audit.csv'),
               'reference_sha256': {f.name: digest(f) for f in reference.glob('water_230*')},
               'convention': 'Primary continuous; total primary_material+secondary_material. Own-peak normalization with display/metric clipping, no depth shift. Full 0<x<=40 cm, plateau 0<x<6 cm and reference>0.1.',
               'secondary_reference_limit': 'FLUKA total-minus-primary difference; shared total-peak metrics, not an independently scored generation.'}
    write(OUT/'summary.json', summary)
    lines = ['# Water230：非均匀 PCG 完整新测试', '',
             '2000 深度步、40 cm、500 能群、14×14 横向单元、8×8 cm 横向域、'
             '41×41 角内部节点、[-1,1]² 角域、sinh alpha=3。'
             '开启 primary、secondary、横向输运、全度量角扩散和 sqrt(q) 能量耦合。'
             '使用已通过独立矩阵/求解及解析解验证的二进制；不拟合幅值、射程或物理参数。', '',
             '## 数值检查', '',
             '- 先完成均匀11、非均匀41各10步完整路径测试，检查 P2 条件概率归一化及面积加权源密度转移守恒。',
             '- 均匀11完整路径各剂量分量与历史已修正 secondary 截负的前10步逐点比较。',
             '- 完整运行检查2000行有限剂量、40 cm终点、primary_material+secondary_material=total；'
             '两套显著PCG真实残差<1e-9，无显著breakdown/maxiter。',
             '- 501个stopping面值与输入表插值一致，primary/secondary stopping数组一致。', '',
             '| 分量 | 平台 MAE / RMSE pp | 0–40 cm MAE / RMSE pp |', '|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['component']} | {r['plateau_mae_pp']:.6f} / {r['plateau_rmse_pp']:.6f} | {r['full_mae_pp']:.6f} / {r['full_rmse_pp']:.6f} |")
    lines += ['', 'Primary主指标采用不含灾变损失的continuous计分；total为含损失primary_material加secondary_material。'
              '曲线截负后各按自身峰值归一化，FLUKA插值到计算深度，不平移。'
              '原始带符号剂量另存raw_components.csv；secondary共同total峰值指标另存common_total_peak_metrics.csv。', '',
              '图：[完整对照](full_comparison.pdf)。命令、输入/源码/二进制哈希和PCG审计位于各运行子目录。'
              'source_validation.json记录完整源项的独立守恒检查；summary.json记录新结果与历史完整运行的差值。', '',
              '复现：OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_verified_nonuniform_full.py']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    write(OUT/'progress.json', {'complete': True, 'depth_cm': 40., 'percent': 100.})
    print(json.dumps(summary, indent=2), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    v = json.loads((VERIFIED/'verification.json').read_text())
    assert v['complete']
    binary = VERIFIED/'build/bfp_full_metric_solver'
    assert digest(binary) == v['binary_sha256']
    for name, sha in v['source_sha256'].items():
        assert digest(SOURCE/name) == sha
    if not (OUT/'source').exists():
        shutil.copytree(SOURCE, OUT/'source')
    for name, sha in v['source_sha256'].items():
        assert digest(OUT/'source'/name) == sha
    full.OUT = OUT
    write(OUT/'pipeline_status.json', {'complete': False, 'stage': 'smoke_and_source_checks'})
    uniform = full.run(binary, 11, 0., 10)
    clustered = full.run(binary, 41, 3., 10)
    checks = [validate(uniform, 11), validate(clustered, 41)]
    old = ROOT/'water230_depth_energy_order_angle11/discrete_energy_ledger/fixed_nx2000/dose_components_audit.csv'
    a = np.genfromtxt(old, delimiter=',', names=True)
    b = np.genfromtxt(uniform/'dose_components_audit.csv', delimiter=',', names=True)
    differences = {k: float(abs(a[k][:10]-b[k]).max()) for k in b.dtype.names}
    assert max(differences.values()) < 1e-9
    write(OUT/'source_validation.json', {'complete': True, 'cases': checks,
          'uniform_first10_max_absolute_differences': differences,
          'primary_verification_sha256': digest(VERIFIED/'verification.json')})
    write(OUT/'pipeline_status.json', {'complete': False, 'stage': 'full_2000_steps'})
    stop = threading.Event()
    monitor = threading.Thread(target=progress, args=(stop,), daemon=True)
    monitor.start()
    try:
        folder = full.run(binary, 41, 3., 2000)
    finally:
        stop.set(); monitor.join()
    analyze(folder)
    write(OUT/'pipeline_status.json', {'complete': True, 'stage': 'analysis_complete'})


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if OUT.exists():
            write(OUT/'pipeline_status.json', {'complete': False, 'stage': 'failed', 'error': repr(error)})
        raise
