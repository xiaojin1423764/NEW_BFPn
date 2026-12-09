"""Controlled PCG test of sampled narrow Gaussian versus explicit nodal delta.

Uses an archived diagnostic binary; never changes solver sources or baselines.
This is primary-only, no transverse transport, original stopping physics.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'water230_angle_peak_resolution'
OUT = ROOT / 'primary_angle_initial_control'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def run(n, mode):
    template = json.loads((REFERENCE / 'n41_full/run_manifest.json').read_text())
    binary = Path(template['command'][0])
    assert digest(binary) == template['binary_sha256'], 'Archived binary changed'
    for path, sha in template['inputs_sha256'].items():
        assert digest(path) == sha, path
    assert digest(template['stopping_table']) == template['stopping_table_sha256']
    folder = OUT / f'n{n}_{mode}'
    if folder.exists():
        assert json.loads((folder / 'status.json').read_text())['complete']
        return folder
    folder.mkdir(parents=True)
    command = template['command'].copy()
    for flag, value in (('--nmu', n), ('--nom', n), ('--output-dir', folder)):
        command[command.index(flag) + 1] = str(value)
    if mode == 'delta':
        command.append('--discrete-angle-delta')
    assert '--primary-only' in command and '--no-transport' in command
    manifest = {**template, 'command': command,
                'grid': {**template['grid'], 'nmu': n, 'nom': n},
                'initial_angle_control': mode,
                'template_manifest_sha256': digest(REFERENCE / 'n41_full/run_manifest.json')}
    write(folder / 'run_manifest.json', manifest)
    write(folder / 'status.json', {'complete': False})
    env = os.environ.copy()
    for key in tuple(env):
        if key.startswith(('BFPN_', 'BFP_')):
            env.pop(key)
    env['OPENBLAS_NUM_THREADS'] = '1'
    start = time.monotonic()
    print(f'Start n={n} {mode}', flush=True)
    with (folder / 'run.log').open('w') as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    dose = np.loadtxt(folder / 'idd_output.txt')
    assert dose.shape == (2000, 2) and np.isfinite(dose).all()
    log = (folder / 'run.log').read_text()
    audits = [dict(x.split('=', 1) for x in line.split() if '=' in x)
              for line in log.splitlines() if line.startswith('PCG_AUDIT ')]
    assert audits, 'Missing independent PCG residual audit'
    for audit in audits:
        for key in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'):
            assert int(audit[key]) == 0, audit
        assert float(audit['max_true_rel']) < 1e-9
    for name in ('primary', 'before_angle', 'after_angle'):
        moments = np.memmap(folder / f'{name}_moments.bin', dtype='float64', mode='r',
                            shape=(2000, 500, 8))
        assert np.isfinite(moments).all()
    write(folder / 'status.json', {'complete': True, 'seconds': time.monotonic() - start,
          'idd_sha256': digest(folder / 'idd_output.txt'), 'pcg_audits': audits})
    print(f'Finish n={n} {mode}: peak={dose[:, 1].max():.10f}', flush=True)
    return folder


def main():
    OUT.mkdir(exist_ok=True)
    comparisons, profiles = [], []
    for n in (11, 21, 41):
        folders = {mode: run(n, mode) for mode in ('gaussian', 'delta')}
        doses = {m: np.loadtxt(p / 'idd_output.txt') for m, p in folders.items()}
        a, b = doses['gaussian'], doses['delta']
        np.testing.assert_array_equal(a[:, 0], b[:, 0])
        row = {'n': n, 'gaussian_peak': float(a[:, 1].max()),
               'delta_peak': float(b[:, 1].max()),
               'max_dose_difference_percent_peak': float(100 * abs(a[:, 1]-b[:, 1]).max()/a[:, 1].max())}
        # Both initializers must describe the same unit-mass nodal delta on
        # these odd grids. Check with the actual J quadrature, not Q1 shape mass.
        h = 2/(n+1)
        u, v = np.meshgrid(np.arange(-(n//2), n//2+1)*h,
                           np.arange(-(n//2), n//2+1)*h)
        J = (1+u*u+v*v)**-1.5
        sampled = np.exp(-(u*u+v*v)/(2e-12))
        sampled /= np.sum(sampled*J)*h*h
        delta = np.zeros_like(sampled)
        delta[n//2, n//2] = 1/(h*h)
        row['initial_J_mass_gaussian'] = float(np.sum(sampled*J)*h*h)
        row['initial_J_mass_delta'] = float(np.sum(delta*J)*h*h)
        row['initial_max_absolute_difference'] = float(abs(sampled-delta).max())
        max_moment = 0.
        for name in ('primary', 'before_angle', 'after_angle'):
            ma, mb = [np.memmap(p / f'{name}_moments.bin', dtype='float64', mode='r',
                               shape=(2000, 500, 8)) for p in folders.values()]
            max_moment = max(max_moment, float(abs(ma-mb).max()))
        row['max_moment_absolute_difference'] = max_moment
        comparisons.append(row)
        for mode, folder in folders.items():
            m = np.memmap(folder / 'primary_moments.bin', dtype='float64', mode='r',
                          shape=(2000, 500, 8))
            for depth in (6., 30., 32.56):
                v = m[int(round(depth/.02))-1].sum(axis=0) * (259/500)
                profiles.append({'n': n, 'mode': mode, 'depth_cm': depth,
                                 'J_mass': float(v[0]), 'mean_r2': float(v[4]/v[0]),
                                 'radial_kurtosis': float(v[6]*v[0]/v[4]**2)})
    for name, rows in (('comparisons', comparisons), ('angular_profiles', profiles)):
        with (OUT / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write(OUT / 'summary.json', {'complete': True, 'comparisons': comparisons,
          'scope': 'Water230 primary-only; no transverse transport; original S/T/loss, full q/G, unchanged PCG binary; not a FLUKA agreement trial.'})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for n in (11, 21, 41):
        for mode, style in (('gaussian', '-'), ('delta', '--')):
            d = np.loadtxt(OUT / f'n{n}_{mode}/idd_output.txt')
            axes[0].plot(d[:, 0], d[:, 1], style, label=f'{n}: {mode}')
        subset = [p for p in profiles if p['n'] == n and p['mode'] == 'gaussian']
        axes[1].plot([p['depth_cm'] for p in subset],
                     [p['radial_kurtosis'] for p in subset], 'o-', label=str(n))
    axes[0].set(xlim=(31, 34), xlabel='Depth (cm)', ylabel='Raw primary IDD',
                title='Changing initializer leaves peak unchanged')
    axes[1].set(xlabel='Depth (cm)', ylabel='J-weighted radial kurtosis',
                title='Angular fourth moments depend strongly on grid')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(OUT / 'initial_angle_control.pdf')
    plt.close(fig)
    lines = ['# Primary 角度初值对照：sampled Gaussian 与显式 delta', '',
             '新运行：同一归档 PCG 二进制、Water230、primary-only、无横向输运、'
             'Nx2000/Ng500、原始 S/T/loss、完整 q/G 和 sqrt(q) 耦合。'
             '每个角网格只改变 --discrete-angle-delta；不是完整 FLUKA 达标试验。', '',
             '| N | sampled Gaussian 峰值 | 显式 delta 峰值 | 全曲线最大差/参考峰 (%) |',
             '|---:|---:|---:|---:|']
    for r in comparisons:
        lines.append(f"| {r['n']} | {r['gaussian_peak']:.10f} | {r['delta_peak']:.10f} | "
                     f"{r['max_dose_difference_percent_peak']:.5g} |")
    lines += ['', '两种初值的 J 加权质量均为 1，节点角分布相同（双精度舍入范围）。'
              '检查了每个运行的 2000 行剂量、完整角矩文件有限性和 PCG 真实残差；'
              '没有显著 breakdown 或达到迭代上限。各项误差见 comparisons.csv。', '',
              '**结论：只把 sampled Gaussian 换成显式离散 delta 不能修复峰值的角网格依赖。**'
              '初始单位质量在两种写法下相同；真正需要改善的是扩散后角分布及其路径历史的表示。'
              '当前结果不能把峰值异常归因于初值归一化写法。', '',
              '角高阶矩仍随网格显著变化，见 angular_profiles.csv 与 initial_angle_control.pdf。'
              '已有机制控制 ../water230_angle_peak_mechanism/README.md 表明：'
              '关闭角扩散或仅在能量/匹配计分中置 sqrt(q)=1 后，峰值角网格依赖基本消失。'
              '这支持“粗角网格的高阶角矩/路径波动误差，经 sqrt(q) 耦合展宽能量历史”这一机制。'
              '置 q=1 仅是诊断，不能作为物理修复。', '',
              '本次没有实现解析核加平滑余项的完整耦合。该方法必须在每个能量组的减速、'
              '角扩散及几何路径历史中保留子网格宽度；只在入口投影一次会重新退化为同一节点 delta。'
              '此前非均匀 PCG 实验已有中心加密证据，见 ../water230_angle_peak_nonuniform/README.md；'
              '它改善分辨率时继续抬高峰值，因此不能推断会把 FLUKA 平台 MAE/RMSE 降到 1 pp 以下。', '',
              '复现：python3 verification/figure9/run_primary_angle_initial_control.py。'
              '输入/二进制哈希、命令、运行与残差审计保存在每个新运行子目录中。']
    (OUT / 'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    main()
