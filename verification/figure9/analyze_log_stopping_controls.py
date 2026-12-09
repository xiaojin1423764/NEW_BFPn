"""Report and plot the log-informed stopping and straggling controls."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_sine_galerkin_bone230 import REF, normalized
from summarize_range_shift import r80

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'range_shift_diagnostic/log_stopping_controls'
FV = ROOT / 'independent_energy_reference/bone_230'


def crossing(x, raw, level):
    y = normalized(raw)
    for i in range(int(np.argmax(y)), len(y) - 1):
        if y[i] >= level >= y[i + 1] and y[i] != y[i + 1]:
            return float(x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    raise ValueError(f'No distal crossing at {level}')


def main():
    metadata = json.loads((OUT / 'metadata.json').read_text())
    reference = np.loadtxt(REF / 'idd_primary_output.txt')
    fx, fy = reference[:, 0], normalized(reference[:, 1])
    reference_r80 = r80(fx, fy)
    definitions = [
        ('baseline', FV / 'baseline', 'Original S', '#626b73', '-'),
        ('I_only', FV / 'I101.96', 'Log I only', '#237aab', '--'),
        ('I_ZA', FV / 'log_I_ZA', 'Log I + Z/A', '#6d47a5', ':'),
        ('all_known', FV / 'log_I_ZA_Tmax_delta', 'Log I + Z/A + Tmax', '#d4551b', '-'),
        ('T_half', FV / 'log_I_ZA_Tmax_delta/T0.5', 'T x 0.5', '#007f86', '--'),
        ('T_double', FV / 'log_I_ZA_Tmax_delta/T2', 'T x 2', '#a64c83', '-.'),
    ]
    rows, curves = [], {}
    for key, folder, label, color, linestyle in definitions:
        path = folder / 'ng64000_dx0.01.csv'
        d = np.genfromtxt(path, delimiter=',', names=True)
        raw = d['dose_eq112'] - d['catastrophic_loss']
        assert len(d) == 2500 and np.isfinite(raw).all()
        value = r80(d['depth_cm'], raw)
        item = {'control': key, 'label': label, 'r80_cm': value,
                'delta_fluka_mm': 10 * (value - reference_r80),
                'peak_depth_cm': float(d['depth_cm'][np.argmax(raw)]),
                'distal_width80_20_mm': 10 * (crossing(d['depth_cm'], raw, .2) - value),
                'source': str(path)}
        rows.append(item)
        curves[key] = (d['depth_cm'], normalized(raw), color, linestyle, label)
    direct = np.genfromtxt(FV / 'ng64000_dx0.01.csv', delimiter=',', names=True)
    direct_raw = direct['dose_eq112'] - direct['catastrophic_loss']
    tabulated_r80_difference = 10 * (rows[0]['r80_cm'] - r80(direct['depth_cm'], direct_raw))
    tabulated_curve_difference = float(np.max(np.abs(curves['baseline'][1] - normalized(direct_raw))))
    assert abs(tabulated_r80_difference) < 1e-5
    assert tabulated_curve_difference < 2e-7
    known_shortening = 10 * (rows[0]['r80_cm'] - rows[3]['r80_cm'])
    t_span = 10 * abs(rows[4]['r80_cm'] - rows[5]['r80_cm'])
    bands = metadata['energy_bands']
    known_csda = metadata['log_I_ZA_Tmax_delta_shortening_mm']
    high_fraction = sum(b['log_I_ZA_Tmax_delta_shortening_mm'] for b in bands if b['energy_low_MeV'] >= 100) / known_csda
    result = {'fluka_primary_r80_cm': reference_r80, 'controls': rows,
              'known_parameters_R80_shortening_mm': known_shortening,
              'known_parameters_CSDA_shortening_mm': known_csda,
              'fraction_CSDA_shortening_above100MeV': high_fraction,
              'T_half_to_double_R80_span_mm': t_span,
              'tabulated_baseline_R80_minus_direct_mm': tabulated_r80_difference,
              'tabulated_baseline_max_normalized_curve_difference': tabulated_curve_difference,
              'limitation': metadata['scope'], 'omitted_stopping_corrections': metadata['omitted']}
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    with (OUT / 'idd_metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), layout='constrained')
    fig.suptitle('Bone 230 MeV | Approximate stopping controls from FLUKA log parameters', fontsize=14)
    table = np.genfromtxt(OUT / 'stopping_comparison.csv', delimiter=',', names=True)
    ax = axes[0, 0]
    for key, label, color, style in (
        ('log_I_only', 'Log I only', '#237aab', '--'),
        ('log_I_ZA', 'Log I + Z/A', '#6d47a5', ':'),
        ('log_I_ZA_Tmax_delta', 'Log I + Z/A + Tmax', '#d4551b', '-'),
    ):
        ax.plot(table['energy_MeV'], 100 * (table[key] / table['baseline'] - 1),
                color=color, ls=style, label=label, lw=1.7)
    ax.set(xlim=(1, 230), xlabel='Energy (MeV)', ylabel='Change in S (%)',
           title='A | Change relative to original stopping power')
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    labels = [f"{b['energy_low_MeV']}-{b['energy_high_MeV']}" for b in bands]
    values = [b['log_I_ZA_Tmax_delta_shortening_mm'] for b in bands]
    ax.bar(labels, values, color='#d4551b', width=.65)
    ax.set(xlabel='Energy band (MeV)', ylabel='CSDA shortening (mm)',
           title=f'B | Total {known_csda:.3f} mm; {100*high_fraction:.1f}% above 100 MeV')
    for i, value in enumerate(values):
        ax.text(i, value + .007, f'{value:.3f}', ha='center', fontsize=8)
    ax.set_ylim(0, max(values) * 1.18)
    for ax, keys, title in (
        (axes[1, 0], ('baseline', 'I_only', 'all_known'), 'C | Continuous primary IDD: changes in S only'),
        (axes[1, 1], ('T_half', 'all_known', 'T_double'), 'D | Same corrected S; change T only'),
    ):
        ax.plot(fx, fy, color='#202020', ls='--', lw=1.7, label='FLUKA primary')
        for key in keys:
            x, y, color, style, label = curves[key]
            if title.startswith('D') and key == 'all_known':
                label = 'T x 1'
            ax.plot(x, y, color=color, ls=style, lw=1.7, label=label)
        ax.set(xlim=(19.4, 21.7), ylim=(-.02, 1.06), xlabel='Depth (cm)',
               ylabel='Normalized IDD', title=title)
        ax.legend(loc='lower left', fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.supxlabel('Log-derived S is an approximation, not an exported FLUKA table. '
                  'All calculated curves: energy only; loss dose omitted; own-peak normalization.', fontsize=9)
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'stopping_range_controls.{extension}', dpi=180)
    plt.close(fig)

    lines = [
        '# 骨组织 230 MeV：日志参数对应的 stopping 替换诊断', '',
        '**这不是 FLUKA 真实阻止本领表。** 本机无 FLUKA 安装，历史审计的原始 '
        '`STOPPING.csv` 也未保存在当前仓库。以下用现有 FLUKA 输出中的参数构造 Bethe 近似，'
        '仅量化已知材料参数差异；尚未验证真实 FLUKA S(E) 替换后的结果。', '',
        '## IDD 结果', '',
        f'FLUKA primary R80 = {reference_r80:.6f} cm。下表为一维能量模型，Ng64000、dx0.01 cm；'
        '均去掉 catastrophic-loss 剂量项，截负后按各自峰值归一化。', '',
        '| 对照 | R80 / cm | 相对 FLUKA / mm | 峰位 / cm | 远端 W80–20 / mm |',
        '|---|---:|---:|---:|---:|',
    ]
    lines += [f"| {r['label']} | {r['r80_cm']:.6f} | {r['delta_fluka_mm']:+.6f} | {r['peak_depth_cm']:.3f} | {r['distal_width80_20_mm']:.4f} |" for r in rows]
    lines += [
        '', f'已知参数共同使一维 R80 缩短 **{known_shortening:.6f} mm**，'
        f"仍比 FLUKA 偏长 **{rows[3]['delta_fluka_mm']:.6f} mm**。"
        '只改变 I 时缩短约 1.027 mm，但日志 Z/A 较低，会抵消约 0.239 mm；'
        '最大能量转移项再抵消约 0.017 mm。不能把单独 I 的效果作为材料参数的净贡献。', '',
        f'T 从 0.5 倍到 2 倍使 R80 的跨度只有 **{t_span:.6f} mm**，'
        '同时明显改变峰宽和峰位。这个范围内的全局 T 倍率无法解释剩余约 2 mm 的 R80 偏移；'
        '该诊断未排除能量相关涨落和非高斯能损模型的影响。', '',
        '## 能段积分', '',
        '以下积分比较原公式和日志参数近似；**不是**代码与真实 FLUKA stopping 的直接比较。', '',
        '| 能段 / MeV | CSDA 缩短 / mm |', '|---|---:|',
    ]
    lines += [f"| {b['energy_low_MeV']}–{b['energy_high_MeV']} | {b['log_I_ZA_Tmax_delta_shortening_mm']:.6f} |" for b in bands]
    lines += [
        '', f'合计 {known_csda:.6f} mm，其中 {100*high_fraction:.2f}% 来自 100–230 MeV。', '',
        '## 已核验的系数和计算', '',
        '- FLUKA PBONE 日志：I=101.96 eV、Z/A=0.51890、rho=1.757 g/cm³。'
        '原代码：有效 I=105.899058 eV、Z/A=0.519494390。',
        '- 按该日志的 Sternheimer 参数，1–260 MeV 内 density effect 为零，'
        '缺少该项不能解释本次范围内的射程偏移。',
        '- 近似表包含 I、Z/A、有限 Tmax；未包含 shell、Barkas、Bloch、Mott 和核阻止本领修正。',
        f'- 表格读取与原解析 S 的基线对照：R80 差 {tabulated_r80_difference:.3g} mm，'
        f'归一化曲线最大差 {tabulated_curve_difference:.3g}；常系数质量/平均能量检验通过。',
        '- stopping-table 输入必须覆盖完整 1–260 MeV 域，单位 MeV/cm；禁止外推。'
        '基线的 T、移除截面、入射能谱在 S 替换时固定。', '',
        '## 下一项需要的证据', '',
        '需要同一 PBONE 材料的**非限制平均质子阻止本领**，覆盖 1–260 MeV，'
        '以区分剩余的 stopping 修正与主粒子能损模型差异。'
        '旧 MGDRAW 审计记录的是局部连续沉积/曲线轨迹长度；由于 delta ray 阈值存在，'
        '该量不能直接当作非限制平均 stopping。', '',
        '真实表可保存为 CSV：`energy_MeV,stopping_MeV_per_cm`，再通过 '
        '`independent_energy_reference.py --stopping-table PATH` 做相同的一维替换；'
        '当前不能据本实验宣布真实 FLUKA S(E) 已解释剩余偏移。', '',
        '## 复现', '', '```bash',
        'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/build_log_stopping_diagnostic.py',
        'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 64000 --dx 0.01 --length 25 --stopping-table verification/figure9/range_shift_diagnostic/log_stopping_controls/log_I_ZA_Tmax_delta.csv',
        '# 对照 baseline.csv、log_I_ZA.csv；涨落诊断增加 --straggling-scale 0.5 或 2。',
        'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_log_stopping_controls.py',
        '```', '',
        '原始日志路径、SHA-256、系数表及能段积分在 `metadata.json`；'
        '各次运行的表路径和 SHA-256 在对应一维结果 JSON；指标在 `summary.json` 和 `idd_metrics.csv`。', '',
    ]
    (OUT / 'README.md').write_text('\n'.join(lines))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
