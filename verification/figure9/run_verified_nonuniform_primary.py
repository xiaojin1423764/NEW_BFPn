"""Run validated uniform/clustered PCG primary controls and score against FLUKA."""
import csv
import json
import os
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, digest, write
from verify_nonuniform_primary_accuracy import OUT, SOURCE
from analyze_water_dst import crossing, normalized


def run(n, alpha, noangle=False):
    validation = json.loads((OUT/'verification.json').read_text())
    assert validation['complete']
    for name, sha in validation['source_sha256'].items():
        assert digest(SOURCE/name) == sha, name
    original = ROOT/'water230_nonuniform_full_angle41/n41_alpha3/run_manifest.json'
    template = json.loads(original.read_text())
    binary = OUT/'build/bfp_full_metric_solver'
    assert digest(binary) == validation['binary_sha256']
    for name, sha in template['inputs_sha256'].items():
        assert digest(name) == sha, name
    assert digest(template['stopping_table']) == template['stopping_table_sha256']
    label = f'n{n}_alpha{alpha:g}'+('_noangle' if noangle else '')
    folder = OUT/label
    if folder.exists():
        assert json.loads((folder/'status.json').read_text())['complete'], folder
        return folder
    folder.mkdir()
    command = template['command'].copy()
    command[0] = str(binary)
    for flag, value in (('--ny', 1), ('--nz', 1), ('--ly', .6), ('--lz', .6),
                        ('--nmu', n), ('--nom', n), ('--output-dir', folder)):
        command[command.index(flag)+1] = str(value)
    command += ['--primary-only', '--no-transport']
    if noangle:
        command += ['--no-angle']
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1', BFPN_ANGLE_MESH_ALPHA=str(alpha),
               BFPN_FULL_MODEL_CAPTURE='1')
    manifest = {**template, 'command': command,
                'binary_sha256': digest(binary),
                'source_files_sha256': validation['source_sha256'],
                'grid': {**template['grid'], 'ny': 1, 'nz': 1, 'nmu': n, 'nom': n},
                'environment': {k: v for k, v in env.items() if k.startswith('BFPN_')},
                'angle_mesh': {'kind': 'sinh', 'alpha': alpha, 'range': [-1, 1]},
                'verification_sha256': digest(OUT/'verification.json'),
                'scope': 'Primary-only, no transverse transport, FLUKA S, full q/G and sqrt(q)'}
    write(folder/'run_manifest.json', manifest)
    write(folder/'status.json', {'complete': False})
    print('Start '+label, flush=True)
    start = time.monotonic()
    with (folder/'run.log').open('w') as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    assert len(d) == 2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    np.testing.assert_allclose(d['depth_cm'], np.arange(1, 2001)*.02, atol=1e-10, rtol=0)
    np.testing.assert_allclose(d['secondary_material'], 0, atol=1e-14, rtol=0)
    faces = np.genfromtxt(folder/'stopping_faces_audit.csv', delimiter=',', names=True)
    table = np.loadtxt(template['stopping_table'], delimiter=',', skiprows=1)
    assert len(faces) == 501
    expected = np.interp(faces['energy_MeV'], table[:, 0], table[:, 1])
    np.testing.assert_allclose(faces['primary_stopping_MeV_per_cm'], expected, atol=1e-11, rtol=1e-13)
    np.testing.assert_array_equal(faces['primary_stopping_MeV_per_cm'], faces['secondary_stopping_MeV_per_cm'])
    for phase in ('primary', 'before_angle', 'after_angle'):
        moments = np.memmap(folder/f'{phase}_moments.bin', dtype='float64', mode='r', shape=(2000, 500, 8))
        assert np.isfinite(moments).all()
    # Independent reconstruction of the stopping score from physical q^-1
    # angle/space moments. Includes the energy-min boundary term.
    moments = np.memmap(folder/'primary_moments.bin', dtype='float64', mode='r', shape=(2000, 500, 8))
    S = faces['primary_stopping_MeV_per_cm']
    h = np.diff(faces['energy_MeV'])
    weights = np.column_stack((h*(S[:-1]+S[1:])/2, h*(S[1:]-S[:-1])/6))
    reconstructed = np.einsum('ngk,gk->n', moments[:, :, 2:4], weights)+S[0]*(moments[:, 0, 2]-moments[:, 0, 3])
    np.testing.assert_allclose(reconstructed, d['primary_stopping'], atol=1e-10, rtol=1e-10)
    audits = [dict(v.split('=', 1) for v in line.split() if '=' in v)
              for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    if not noangle:
        assert len(audits) == 2
        for a in audits:
            assert float(a['max_true_rel']) < 1e-9
            for k in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'):
                assert int(a[k]) == 0
    write(folder/'status.json', {'complete': True, 'seconds': time.monotonic()-start,
          'rows': len(d), 'pcg_audits': audits,
          'stopping_score_max_absolute_difference': float(abs(reconstructed-d['primary_stopping']).max()),
          'dose_sha256': digest(folder/'dose_components_audit.csv')})
    print('Finish '+label, flush=True)
    return folder


def analyze(folders):
    reference = ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt'
    ref = np.loadtxt(reference)
    fx, fy = ref[:, 0], normalized(ref[:, 1])
    rows, curves, profiles = [], {}, []
    for folder in folders:
        d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        x, raw = d['depth_cm'], d['primary_continuous']
        y, fr = normalized(raw), np.interp(x, fx, fy)
        mask = (x > 0)&(x < min(6., crossing(fx, fy, .5, distal=False)))&(fr > .1)
        error = 100*(y-fr)
        rows.append({'case': folder.name, 'peak_continuous': float(raw.max()),
                     'peak_material': float(d['primary_material'].max()),
                     'peak_depth_cm': float(x[raw.argmax()]),
                     'FWHM_mm': float(10*(crossing(x, y, .5)-crossing(x, y, .5, distal=False))),
                     'plateau_nodes': int(mask.sum()),
                     'plateau_mae_pp': float(abs(error[mask]).mean()),
                     'plateau_rmse_pp': float(np.sqrt(np.mean(error[mask]**2))),
                     'full_mae_pp': float(abs(error).mean()),
                     'full_rmse_pp': float(np.sqrt(np.mean(error**2))),
                     'negative_min_percent_peak': float(100*raw.min()/raw.max())})
        curves[folder.name] = (x, raw, y, error)
        moments = np.memmap(folder/'primary_moments.bin', dtype='float64', mode='r', shape=(2000, 500, 8))
        for depth in (6., 30., 32.56):
            m = moments[int(round(depth/.02))-1].sum(axis=0)*(259/500)
            profiles.append({'case': folder.name, 'depth_cm': depth, 'J_mass': float(m[0]),
                             'mean_r2': float(m[4]/m[0]),
                             'radial_kurtosis': float(m[6]*m[0]/m[4]**2) if abs(m[4]) > 1e-30 else None})
    # End-to-end uniform regression with exactly matching original controls.
    for n in (11, 41):
        oldroot = ROOT/('water230_angle_peak_mechanism' if n == 11 else 'water230_angle_peak_resolution')
        old = np.loadtxt(oldroot/f'n{n}_full/idd_output.txt')
        current = np.genfromtxt(OUT/f'n{n}_alpha0/dose_components_audit.csv', delimiter=',', names=True)
        np.testing.assert_allclose(current['primary_material'], old[:, 1], atol=1e-9, rtol=0)
    np.testing.assert_allclose(curves['n41_alpha0_noangle'][1], curves['n61_alpha3_noangle'][1], atol=1e-9, rtol=0)
    with (OUT/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (OUT/'angular_profiles.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(profiles[0]))
        writer.writeheader(); writer.writerows(profiles)
    np.savetxt(OUT/'continuous_primary_curves.csv',
               np.column_stack([next(iter(curves.values()))[0]]+[c[1] for c in curves.values()]),
               delimiter=',', header='depth_cm,'+','.join(curves), comments='')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for label, (x, raw, y, error) in curves.items():
        if 'noangle' in label:
            continue
        axes[0, 0].plot(x, raw, label=label)
        axes[0, 1].plot(x, y, label=label)
        axes[1, 0].plot(x, error, label=label)
        axes[1, 1].plot(x, error, label=label)
    axes[0, 0].set(xlim=(31, 34), title='Raw continuous primary peak', ylabel='Dose')
    axes[0, 1].plot(fx, fy, 'k--', label='FLUKA')
    axes[0, 1].set(xlim=(0, 40), title='Independently peak-normalized IDD')
    axes[1, 0].set(xlim=(0, 6), title='Entrance plateau residual', ylabel='Error (pp)')
    axes[1, 1].set(xlim=(31, 34), title='Bragg region residual', ylabel='Error (pp)')
    for ax in axes.ravel():
        ax.set_xlabel('Depth (cm)'); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.savefig(OUT/'primary_comparison.pdf'); plt.close(fig)
    a = next(r for r in rows if r['case'] == 'n41_alpha3')
    b = next(r for r in rows if r['case'] == 'n61_alpha3')
    write(OUT/'summary.json', {'complete': True, 'metrics': rows,
          'clustered_41_to_61_peak_change_percent': 100*(b['peak_continuous']/a['peak_continuous']-1),
          'reference_sha256': digest(reference),
          'verification_sha256': digest(OUT/'verification.json'),
          'limits': 'Reduced primary-only experiment without transverse transport. FLUKA agreement does not validate the full primary/secondary model.'})
    validation = json.loads((OUT/'verification.json').read_text())
    mass = json.loads((OUT/'mass_balance_verification.json').read_text())
    max_error = max(max(s['relative_errors']) for c in validation['gpu_cpu'] for s in c['solves'])
    max_res = max(max(s['true_relative_residuals']) for c in validation['gpu_cpu'] for s in c['solves'])
    max_mass = max(c['max_relative_J_mass_boundary_balance_error'] for c in mass['checks'])
    score_error = max(json.loads((p/'status.json').read_text())['stopping_score_max_absolute_difference'] for p in folders)
    change = 100*(b['peak_continuous']/a['peak_continuous']-1)
    lines = ['# Water230：非均匀 PCG primary 数值验证及 41/61 配对', '',
             '本轮新运行：2000 深度步至 40 cm、500 能群、primary-only、关闭横向输运，'
             '角域保持 [-1,1]²。保留完整 q/G、sqrt(q)、T/loss 和 FLUKA PWATER stopping。'
             '横向采用归一化 1×1 单元隔离角度—能量机制；不是完整 14×14 横向输运/secondary 达标试验。', '',
             '## 数值验证', '',
             '- 每个实际物理矩形单元重建 Q1 刚度；2×2 Gauss 积分；包含混合项。'
             '质量采用正的节点双控制区面积乘 q^-2；这是节点求积集总质量，不是完整一致质量矩阵。',
             '- 独立 Python/CPU 组装与 C++ 刚度、质量、GPU 缓存 q、sqrt(q)、剂量 J 权重逐项比较通过。'
             '刚度对称、Dirichlet 刚度最小特征值为正。',
             f'- 11 均匀、41/61 强中心加密网格上，五档散射系数，各自检查 delta、物理 Gaussian、带符号输入。'
             f'GPU/CPU 最大相对解误差 {max_error:.3g}，最大真实相对残差 {max_res:.3g}。',
             '- 已知解析解 chi=(1-u²)(1-v²)，验证 -div(G grad chi)+q^-2 chi=f：'
             '负载与误差用独立 5×5 Gauss 积分，检验角刚度与质量权重一起逼近方程。',
             '',
             '| N | 相对 L2 误差 | 观察阶 |', '|---:|---:|---:|']
    for r in validation['manufactured']:
        order = f"{r['observed_L2_order']:.4g}" if 'observed_L2_order' in r else '—'
        lines.append(f"| {r['n']} | {r['relative_L2_error']:.7g} | {order} |")
    lines += ['', f'- J 加权质量变化与 CN 离散边界移出量核对，最大相对缺口 {max_mass:.3g}，'
              '落在实际 PCG 残差给出的范数界内；不把有 Dirichlet 边界的角扩散误称为严格零损失。',
              f'- 全部新运行的 stopping 剂量由物理角矩独立重建，最大绝对差 {score_error:.3g}；'
              '501 个 stopping 面值与输入表插值一致，primary/secondary stopping 数组一致。',
              '- alpha=0 的 11/41 曲线与历史同配置的原始 material 剂量逐点误差 <1e-9；'
              '关闭角扩散后，均匀41与非均匀61的 continuous 剂量逐点误差 <1e-9。'
              '所有运行 2000 行剂量/角矩有限，显著 PCG 真实残差 <1e-9，无显著 breakdown/maxiter。', '',
              '## 结果', '',
              'Primary 主结果使用 continuous score（去灾变损失），material score 的峰值另列在 metrics.csv。'
              '相对 FLUKA 时曲线截负后按自身峰值归一化，无深度/幅值拟合。'
              '平台为 0<x<6 cm、参考值>0.1（299 点），全区为 0<x<=40 cm，单位 pp。', '',
              '| 网格 | Continuous 峰值 | 半高宽 mm | 平台 MAE / RMSE pp | 全区 MAE / RMSE pp |',
              '|---|---:|---:|---:|---:|']
    for r in rows:
        if 'noangle' not in r['case']:
            lines.append(f"| {r['case']} | {r['peak_continuous']:.9f} | {r['FWHM_mm']:.6f} | "
                         f"{r['plateau_mae_pp']:.6f} / {r['plateau_rmse_pp']:.6f} | "
                         f"{r['full_mae_pp']:.6f} / {r['full_rmse_pp']:.6f} |")
    lines += ['', f'强中心加密41→61的 continuous 峰值变化为 {change:+.6f}%。'
              '角分辨率稳定性与 FLUKA 一致性分别判断；不能仅根据峰高/MAE挑网格。', '',
              '## 范围与限制', '',
              '上述检查提供了非均匀离散、实现、求解和计分的数值证据；不构成对全部输入的绝对正确性保证。'
              '仅用两档峰值不能给出严格误差上界，解析解试验只覆盖所列平滑方程。'
              'Q1/CN 不保证无条件非负，原始负尾部未截断，metrics.csv 保留最小值；截负只用于指标/显示。'
              '本轮不改变物理参数或抑制几何耦合，也未实施新 secondary 模型。', '',
              '原始完整模型求解器不输出 primary-only 分项审计，本轮在隔离 source/ 中仅补上诊断输出，'
              '见 primary_scoring_only.patch；所有推进核保持相同。初次缺少输出的运行保留于 '
              'failed_missing_primary_audit_n11_alpha0/，不纳入结果。', '',
              '产物：[对照图](primary_comparison.pdf)、metrics.csv、angular_profiles.csv、'
              'continuous_primary_curves.csv、verification.json、mass_balance_verification.json、summary.json。', '',
              '复现（仓库根目录，Figure9 venv）：', '', '```bash',
              'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/verify_nonuniform_primary_accuracy.py',
              'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/verify_nonuniform_primary_mass.py',
              'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_verified_nonuniform_primary.py',
              '```']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    folders = [run(n, alpha, noangle) for n, alpha, noangle in
               ((11, 0., False), (41, 0., False), (41, 3., False), (61, 3., False),
                (41, 0., True), (61, 3., True))]
    analyze(folders)
