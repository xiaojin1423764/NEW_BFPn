"""Compare paired full/q=1 dose scores on Water100/230, old T, angles11/21."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_water_dst import normalized
from run_dose_formula_matrix import OUT
from run_low_energy_stopping_audit import ROOT, digest, write

COMPONENTS = {
    'primary_continuous': ('primary_continuous', 'Primary continuous'),
    'total_eq108_109': ('last_total', 'Total: Eq. (10.8) + (10.9)'),
    'primary_eq108': ('primary_material', 'Primary Eq. (10.8), includes catastrophic loss'),
    'secondary_eq109': ('secondary_material', 'Secondary Eq. (10.9)'),
}
SCORES = ('full_angular', 'small_angle_score_only')
COLORS = {11: '#007f86', 21: '#ca541c'}


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def refs(case):
    folder = ROOT.parents[2] / f'BFPn_GPU/fluka_inputs/paper_homogeneous/water_{case[5:]}'
    files = [folder / 'idd_primary_output.txt', folder / 'idd_secondary_difference.txt']
    p, t = [np.loadtxt(f) for f in files]
    np.testing.assert_array_equal(p[:, 0], t[:, 0])
    # Raw FLUKA integrated dose is GeV/cm/incident primary; solver uses MeV/cm.
    primary = 1000 * p[:, 1]
    secondary = 1000 * t[:, 1]
    total = primary + secondary
    np.testing.assert_allclose(normalized(total), t[:, 3], atol=1e-12, rtol=1e-12)
    data = {'primary_continuous': primary, 'primary_eq108': primary,
            'secondary_eq109': secondary, 'total_eq108_109': total}
    return p[:, 0], data, {str(f): digest(f) for f in files}


def errors(a, b):
    delta = a - b
    return float(np.mean(np.abs(delta))), float(np.sqrt(np.mean(delta ** 2)))


def plot_curves(ax, case, component, runs, references, raw=False, zoom=False):
    fx, ref, _ = references[case]
    fy = ref[component] if raw else normalized(ref[component])
    ax.plot(fx, fy, 'k--', lw=1.3, label='FLUKA')
    for angle in (11, 21):
        if (case, angle) not in runs:
            continue
        data = runs[case, angle]
        for score in SCORES:
            y = data['curves'][component][score]
            if not raw:
                y = normalized(y)
            ax.plot(data['x'], y, color=COLORS[angle],
                    ls='-' if score == SCORES[0] else ':', lw=1.5,
                    label=f'{angle}x{angle}, ' + ('full dose' if score == SCORES[0] else 'q=1 dose'))
    length = 40 if case == 'water230' else 10
    xlim = (0, length)
    if zoom:
        peak = fx[np.argmax(ref[component])]
        xlim = (peak - (1.5 if length == 40 else .7), peak + (.8 if length == 40 else .4))
    ax.set(title=f'{case.capitalize()} | {COMPONENTS[component][1]}', xlabel='Depth (cm)',
           ylabel='IDD (MeV/cm/incident primary)' if raw else 'Peak-normalized IDD', xlim=xlim)
    if not raw:
        ax.set_ylim(-.02, 1.06)
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    runs, metrics, references, checks = {}, [], {}, {}
    for case in ('water230', 'water100'):
        references[case] = refs(case)
        fx, ref, _ = references[case]
        for angle in (11, 21):
            folder = out / f'{case}_angle{angle}_T_old'
            status_path = folder / 'status.json'
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            if not status.get('complete'):
                assert args.partial, f'Not complete: {folder}'
                continue
            manifest = json.loads((folder / 'run_manifest.json').read_text())
            assert manifest['T'] == 'old' and manifest['same_state_scoring']
            assert '--paper-strict' in manifest['command']
            assert not any('straggling-scale' in s for s in manifest['command'])
            for name, sha in status['outputs_sha256'].items():
                assert digest(folder / name) == sha
            d = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
            s = np.genfromtxt(folder / 'small_angle_dose.csv', delimiter=',', names=True)
            x = d['depth_cm']
            np.testing.assert_array_equal(x, s['depth_cm'])
            assert len(x) == 2000
            curves, columns, headers = {}, [x], ['depth_cm']
            for component, (field, _) in COMPONENTS.items():
                full, small = d[field], s[component]
                curves[component] = dict(zip(SCORES, (full, small)))
                refnorm = np.interp(x, fx, normalized(ref[component]))
                refraw = np.interp(x, fx, ref[component])
                for score, y in curves[component].items():
                    mae, rmse = errors(100 * normalized(y), 100 * refnorm)
                    raw_mae, raw_rmse = errors(y, refraw)
                    # Common FLUKA peak also preserves absolute amplitude error.
                    common_mae, common_rmse = errors(100 * y / max(ref[component]), 100 * refraw / max(ref[component]))
                    metrics.append(dict(case=case, angle=angle, T='old', component=component, score=score,
                        mae_pp=mae, rmse_pp=rmse, raw_mae_MeV_per_cm=raw_mae, raw_rmse_MeV_per_cm=raw_rmse,
                        fluka_peak_scaled_mae_pp=common_mae, fluka_peak_scaled_rmse_pp=common_rmse,
                        raw_peak=float(max(y)), peak_depth_cm=float(x[np.argmax(y)]),
                        raw_peak_change_from_full_percent=float(100 * (max(y) / max(full) - 1)),
                        max_normalized_change_from_full_pp=float(100 * max(abs(normalized(y) - normalized(full)))),
                        raw_signed_integral_MeV=float(np.trapezoid(y, x)),
                        negative_raw_count=int(np.count_nonzero(y < 0))))
                    columns.extend((y, normalized(y)))
                    headers.extend((f'{component}_{score}_raw', f'{component}_{score}_normalized'))
                columns.extend((refraw, refnorm))
                headers.extend((f'{component}_FLUKA_raw', f'{component}_FLUKA_normalized'))
            np.savetxt(folder / 'paired_idd_curves.csv', np.column_stack(columns), delimiter=',',
                       header=','.join(headers), comments='')
            checks[folder.name] = status
            runs[case, angle] = dict(x=x, curves=curves, folder=folder)
    assert runs, 'No completed runs'
    complete = len(runs) == 4
    save_csv(out / 'metrics.csv', metrics)
    grid, psi_grid = [], []
    for case in ('water230', 'water100'):
        if any((case, a) not in runs for a in (11, 21)):
            continue
        a, b = [runs[case, angle] for angle in (11, 21)]
        np.testing.assert_array_equal(a['x'], b['x'])
        for component in COMPONENTS:
            for score in SCORES:
                y11, y21 = [run['curves'][component][score] for run in (a, b)]
                r11, r21 = [next(r for r in metrics if r['case'] == case and r['angle'] == angle
                    and r['component'] == component and r['score'] == score) for angle in (11, 21)]
                nmae, nrmse = errors(100 * normalized(y11), 100 * normalized(y21))
                rmae, rrmse = errors(y11, y21)
                grid.append(dict(case=case, component=component, score=score,
                    delta_MAE_21_minus_11_pp=r21['mae_pp'] - r11['mae_pp'],
                    delta_RMSE_21_minus_11_pp=r21['rmse_pp'] - r11['rmse_pp'],
                    grid_difference_mae_pp=nmae, grid_difference_rmse_pp=nrmse,
                    grid_difference_raw_mae=rmae, grid_difference_raw_rmse=rrmse))
        m11, m21 = [np.loadtxt(run['folder'] / 'energy_moments.txt').reshape(2000, 500, 5) for run in (a, b)]
        np.testing.assert_array_equal(m11[:, :, :3], m21[:, :, :3])
        for col in (3, 4):
            # Only coordinate angular/transverse integrals of primary+secondary,
            # not a full phase-space norm or a measured convergence order.
            den = float(np.sum(abs(m21[:, :, col])))
            psi_grid.append(dict(case=case, coefficient=f'psi{col-2}',
                total_coordinate_integral_relative_L1=float(np.sum(abs(m11[:, :, col] - m21[:, :, col])) / den)))
    save_csv(out / 'grid_comparison.csv', grid)
    save_csv(out / 'psi_integral_grid_comparison.csv', psi_grid)
    interactions = []
    for case in ('water230', 'water100'):
        for component in COMPONENTS:
            pair = [r for r in grid if r['case'] == case and r['component'] == component]
            if len(pair) == 2:
                f, s = pair
                interactions.append(dict(case=case, component=component,
                    full_delta_grid_MAE_pp=f['delta_MAE_21_minus_11_pp'],
                    small_delta_grid_MAE_pp=s['delta_MAE_21_minus_11_pp'],
                    change_in_grid_delta_MAE_pp=s['delta_MAE_21_minus_11_pp'] - f['delta_MAE_21_minus_11_pp'],
                    full_delta_grid_RMSE_pp=f['delta_RMSE_21_minus_11_pp'],
                    small_delta_grid_RMSE_pp=s['delta_RMSE_21_minus_11_pp'],
                    change_in_grid_delta_RMSE_pp=s['delta_RMSE_21_minus_11_pp'] - f['delta_RMSE_21_minus_11_pp']))
    save_csv(out / 'formula_grid_interaction.csv', interactions)
    replay = {}
    prior = ROOT / 'small_angle_dose_water230_angle11/full'
    if ('water230', 11) in runs and (prior / 'small_angle_dose.csv').exists():
        for name in ('dose_components_audit.csv', 'small_angle_dose.csv'):
            old = np.genfromtxt(prior / name, delimiter=',', names=True)
            new = np.genfromtxt(runs['water230', 11]['folder'] / name, delimiter=',', names=True)
            replay[name] = max(float(max(abs(old[k] - new[k]))) for k in new.dtype.names)
            assert replay[name] < 1e-8, replay
    with PdfPages(out / 'idd_comparison.pdf') as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
        fig.suptitle('Old T only | same transported psi, paired full/q=1 dose' + ('' if complete else ' | PARTIAL'))
        for row, case in enumerate(('water230', 'water100')):
            for col, component in enumerate(('primary_continuous', 'total_eq108_109')):
                plot_curves(axes[row, col], case, component, runs, references)
        pdf.savefig(fig)
        fig.savefig(out / 'idd_comparison.png', dpi=160)
        plt.close(fig)
        # Compact eight-row table from the reported primary/total comparison.
        fig, ax = plt.subplots(figsize=(13, 8))
        ax.axis('off')
        fig.suptitle('Water230 / Water100 | old T | MAE / RMSE against FLUKA', fontsize=17)
        rows = []
        for case in ('water230', 'water100'):
            for component, label in (('primary_continuous', 'Continuous primary'),
                                     ('total_eq108_109', 'Total')):
                for angle in (11, 21):
                    match = [r for r in metrics if (r['case'], r['component'], r['angle']) == (case, component, angle)]
                    if len(match) != 2:
                        continue
                    full, small = match
                    rows.append([case.capitalize(), f'{angle} x {angle}', label,
                        f"{full['mae_pp']:.4f} / {full['rmse_pp']:.4f}",
                        f"{small['mae_pp']:.4f} / {small['rmse_pp']:.4f}"])
        tab = ax.table(cellText=rows,
            colLabels=['Case', 'Angular grid', 'Component', 'Full dose\nMAE / RMSE (pp)',
                       'Small-angle dose\nMAE / RMSE (pp)'],
            cellLoc='center', bbox=[.01, .23, .98, .66], colWidths=[.13, .13, .22, .26, .26])
        tab.auto_set_font_size(False)
        tab.set_fontsize(12)
        for (row, col), cell in tab.get_celld().items():
            cell.set_edgecolor('#c8ced2')
            if row == 0:
                cell.set_facecolor('#dfe6e9')
                cell.set_text_props(weight='bold')
            elif row % 2 == 0:
                cell.set_facecolor('#f3f6f7')
        fig.text(.13, .17, 'Same transported psi for both dose formulas; old T in all four runs.', fontsize=11)
        fig.text(.13, .13, 'Each curve clipped at zero and normalized to its own peak; no depth shift. Errors in percentage points (pp).', fontsize=10)
        fig.text(.13, .09, 'Continuous primary excludes catastrophic loss; strict primary and all components are tabulated on the final page.', fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
        fig.suptitle('Old T | FLUKA error versus angular grid | same psi for the paired dose formulas')
        for row, case in enumerate(('water230', 'water100')):
            for col, component in enumerate(('primary_continuous', 'total_eq108_109')):
                ax = axes[row, col]
                for score in SCORES:
                    match = [r for r in metrics if r['case'] == case and r['component'] == component and r['score'] == score]
                    for key, color in (('mae_pp', '#007f86'), ('rmse_pp', '#ca541c')):
                        ax.plot([r['angle'] for r in match], [r[key] for r in match],
                            color=color, ls='-' if score == SCORES[0] else ':',
                            marker='o' if score == SCORES[0] else 's',
                            label=('MAE' if key == 'mae_pp' else 'RMSE') + (' full dose' if score == SCORES[0] else ' q=1 dose'))
                ax.set(title=f'{case.capitalize()} | {COMPONENTS[component][1]}',
                    xlabel='Angular nodes per direction', ylabel='Error (pp)', xticks=[11, 21], xlim=(10, 22))
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)
        pdf.savefig(fig)
        fig.savefig(out / 'metric_grid_comparison.png', dpi=160)
        plt.close(fig)
        for case in ('water230', 'water100'):
            for mode in ('normalized', 'peak', 'raw'):
                fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
                fig.suptitle(f'{case.capitalize()} | old T | {mode} | solid: full; dotted: q=1 dose only')
                for ax, component in zip(axes.flat, COMPONENTS):
                    plot_curves(ax, case, component, runs, references, raw=mode == 'raw', zoom=mode == 'peak')
                pdf.savefig(fig)
                if mode == 'raw':
                    fig.savefig(out / f'{case}_raw.png', dpi=150)
                plt.close(fig)
            fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
            fig.suptitle(f'{case.capitalize()} | same psi: q=1 minus full dose, independently peak normalized')
            for ax, component in zip(axes.flat, COMPONENTS):
                for angle in (11, 21):
                    if (case, angle) not in runs:
                        continue
                    run = runs[case, angle]
                    full, small = [run['curves'][component][s] for s in SCORES]
                    ax.plot(run['x'], 100 * (normalized(small) - normalized(full)), color=COLORS[angle], label=f'{angle}x{angle}')
                ax.set(title=COMPONENTS[component][1], xlabel='Depth (cm)', ylabel='Dose formula difference (pp)')
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(13, 9))
        ax.axis('off')
        fig.suptitle('MAE / RMSE (pp) against FLUKA | each curve normalized to its own peak')
        rows = []
        for case in ('water230', 'water100'):
            for component in COMPONENTS:
                for angle in (11, 21):
                    match = [r for r in metrics if (r['case'], r['component'], r['angle']) == (case, component, angle)]
                    if len(match) != 2:
                        continue
                    f, s = match
                    rows.append([case, str(angle), component,
                        f"{f['mae_pp']:.6f} / {f['rmse_pp']:.6f}", f"{s['mae_pp']:.6f} / {s['rmse_pp']:.6f}"])
        tab = ax.table(cellText=rows, colLabels=['Case', 'Angles', 'Component', 'Full MAE / RMSE', 'q=1 MAE / RMSE'],
                       cellLoc='center', bbox=[.02, .08, .96, .85], colWidths=[.12, .07, .25, .28, .28])
        tab.auto_set_font_size(False)
        tab.set_fontsize(8)
        pdf.savefig(fig)
        plt.close(fig)
    summary = dict(complete=complete, T='old', full_runs=len(runs), metrics=metrics, grid_comparison=grid,
        formula_grid_interaction=interactions,
        psi_integral_grid_comparison=psi_grid, checks=checks, previous_water230_angle11_replay=replay,
        reference_sha256={case: data[2] for case, data in references.items()},
        metrics_convention='2000 solver depths, 0<x<=40cm or10cm, equal sample weights; negatives clipped only for own-peak normalization. Reference normalized on native grid before interpolation. No depth shift or fitted amplitude.',
        raw_metrics_convention='Unclipped signed solver dose vs FLUKA integrated dose times1000 (GeV/cm to MeV/cm); reference interpolated before raw error. Common FLUKA peak scaled metrics retain amplitude error.',
        psi_convention='Total primary+secondary psi1/psi2 integrated using du*dv*dy*dz and transverse trapezoid; no angular J. Uniform grids only. Two grids do not establish an order.',
        score_change='Dose only: sqrt(q)->1 and J=q^-3/2->1, hence combined q^-1->1. Same in-memory psi arrays; full transport unchanged.',
        caveats=['Strict primary includes catastrophic loss, continuous primary does not.',
                 'FLUKA secondary is total minus primary, not a collision-order tally.',
                 '230MeV secondary table reused at100MeV to preserve previous experiment inputs.',
                 'This comparison tests explicit angular dose factors; common errors in both functionals remain possible.'])
    summary['controls'] = {name: json.loads((out / name / 'status.json').read_text())
        for name in ('baseline_regression10', 'axis_identity10')}
    summary['static_score_validation'] = json.loads((out / 'static_score_validation.json').read_text())
    write(out / 'summary.json', summary)
    lines = ['# Water230 / Water100：旧 T、11/21角网格、同一 ψ 的两种 dose 计分', '',
        '**状态：' + ('四组完整计算完成。' if complete else f'运行中，已完成 {len(runs)}/4 组。') + '**', '',
        '按用户最新要求只用旧 T，只报告 MAE/RMSE。每次完整 primary+secondary 输运结束一步后，两种公式读取同一份内存 ψ₁、ψ₂；不重算、不缩放 ψ。', '']
    for case in ('water230', 'water100'):
        selected = [r for r in grid if r['case'] == case and r['component'] == 'primary_continuous']
        if len(selected) == 2 and all(r['delta_MAE_21_minus_11_pp'] > 0 and r['delta_RMSE_21_minus_11_pp'] > 0 for r in selected):
            lines += [f"**{case}：continuous primary 在两种 dose 公式下，11→21 的 MAE/RMSE 均上升。仅去掉 dose 显式角度因子没有消除此现象。**", '']
    lines += ['## 归一化误差', '',
        'MAE/RMSE 单位为百分点 pp；每条曲线截负后独立峰归一化。参考先在原生网格归一化，再插值到2000个求解深度。无深度平移，无振幅拟合。', '',
        '| 算例 | 角网格 | 分量 | 完整公式 MAE / RMSE | 小角计分 MAE / RMSE |',
        '|---|---:|---|---:|---:|']
    for case in ('water230', 'water100'):
        for component in COMPONENTS:
            for angle in (11, 21):
                match = [r for r in metrics if (r['case'], r['component'], r['angle']) == (case, component, angle)]
                if len(match) == 2:
                    f, s = match
                    lines.append(f"| {case} | {angle} | {component} | {f['mae_pp']:.6f} / {f['rmse_pp']:.6f} | {s['mae_pp']:.6f} / {s['rmse_pp']:.6f} |")
    lines += ['', '## 11→21 的 FLUKA 误差变化', '',
        '负值表示加密后误差降低，正值表示上升；两层网格不能单独给出收敛阶。', '',
        '| 算例 | 分量 | 公式 | ΔMAE / pp | ΔRMSE / pp |', '|---|---|---|---:|---:|']
    for r in grid:
        lines.append(f"| {r['case']} | {r['component']} | {r['score']} | {r['delta_MAE_21_minus_11_pp']:+.6f} | {r['delta_RMSE_21_minus_11_pp']:+.6f} |")
    lines += ['', '## 原始绝对剂量误差', '',
        '以下不截负、不做独立峰归一化；单位 MeV/cm/入射粒子。', '',
        '| 算例 | 角网格 | 分量 | 完整公式 MAE / RMSE | 小角计分 MAE / RMSE |',
        '|---|---:|---|---:|---:|']
    for case in ('water230', 'water100'):
        for component in ('primary_continuous', 'total_eq108_109', 'primary_eq108'):
            for angle in (11, 21):
                match = [r for r in metrics if (r['case'], r['component'], r['angle']) == (case, component, angle)]
                if len(match) == 2:
                    f, s = match
                    lines.append(f"| {case} | {angle} | {component} | {f['raw_mae_MeV_per_cm']:.6f} / {f['raw_rmse_MeV_per_cm']:.6f} | {s['raw_mae_MeV_per_cm']:.6f} / {s['raw_rmse_MeV_per_cm']:.6f} |")
    lines += ['', '## 原始剂量与验证', '',
        '`metrics.csv` 同时保留不截负、不独立归一化的绝对 MAE/RMSE（MeV/cm/入射粒子），以及共同 FLUKA 峰归一化后的 MAE/RMSE。这样不会由独立峰归一化掩盖幅值变化。原始 FLUKA GeV/cm 转为 MeV/cm。', '',
        '完整模型采用2000深度步、500能群（1–260MeV）、14×14横向单元、8×8cm横向域、相同均匀投影角域 u,v∈(-1,1)，边界为零。Water230为0–40cm，Water100为0–10cm。令 q=1+u²+v²，仅 dose 中的 sqrt(q) 与 q^-3/2 变为1，合并权重由 q^-1 变为1；角输运、角积分节点和原 ψ 保留。旧 T 用于 primary 与 secondary，未加载实测 T 或新增物理项。', '',
        'primary_eq108 含灾变损失，primary_continuous 不含；二者不能混称。secondary 参考是 FLUKA total-primary，非严格碰撞阶数计分。Water100 沿用前序实验的230MeV secondary表，未在本实验重拟合。', '',
        '10步基线回归核对原 dose 和保存的 ψ 积分；关闭角扩散时轴上 primary 的两种公式完全相同。secondary 源本身可出射到轴外，因此不适用该轴上恒等检查。各完整运行核对原有基线、PCG真残差、输出有限性及文件哈希。`summary.json` 保存明细。', '',
        '**本实验只能检验 dose 显式角度因子的影响，不能据此排除两种公式共有的能量算子、边界项或与 FLUKA 局部沉积定义的差异。**', '',
        '## 文件', '',
        '- `idd_comparison.pdf`：全域、峰区、原始剂量、两种公式之差和误差表。',
        '- `idd_comparison.png`：continuous primary / total 的四组对照。',
        '- `metrics.csv`、`grid_comparison.csv`：全部分量的指标及11→21变化。',
        '- `metric_grid_comparison.png`：两种 dose 公式下的 MAE/RMSE 随角网格变化；`formula_grid_interaction.csv` 记录改公式前后加密误差增量的差。',
        '- 各运行目录 `paired_idd_curves.csv`：原始/归一化曲线及插值参考。',
        '- `energy_moments.txt`：每深度/能群的 total ψ₁、ψ₂ 坐标积分，并非完整相空间快照。',
        '- `score_only.patch`、`run_manifest.json`：源码改动与全部参数/输入哈希。', '',
        '## 复现', '', '```bash',
        'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_dose_formula_matrix.py',
        'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_dose_formula_matrix.py',
        '```', '']
    (out / 'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(complete=complete, full_runs=len(runs), metrics=metrics), indent=2))


if __name__ == '__main__':
    main()
