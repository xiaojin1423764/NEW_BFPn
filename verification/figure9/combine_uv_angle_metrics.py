"""Combine measured 11x11 and 21x21 Figure 9 errors in one table."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'eq112_113_weak_reference_secondary'
SOURCES = {
    11: ROOT / 'uv_four_case/pdf_page2_11x11_metrics.csv',
    21: ROOT / 'uv_four_case_angle21/pdf_page2_21x21_metrics.csv',
}
FIELDS = [
    'delta_r90_mm', 'delta_r80_mm', 'delta_r50_mm', 'delta_w80_20_mm',
    'plateau_mae_pp', 'plateau_rmse_pp', 'plateau_max_pp',
]
HEADERS = ['ΔR90 (mm)', 'ΔR80 (mm)', 'ΔR50 (mm)', 'ΔW80–20 (mm)',
           '平台 MAE (pp)', '平台 RMSE (pp)', '平台最大差 (pp)']
CASES = ('water100', 'water230', 'bone100', 'bone230')
MODES = ('primary', 'total')

by_angle = {}
for angle, path in SOURCES.items():
    with path.open(newline='') as handle:
        source_rows = list(csv.DictReader(handle))
    assert len(source_rows) == 8
    by_angle[angle] = {(row['case'], row['mode']): row for row in source_rows}
    assert set(by_angle[angle]) == {(case, mode) for case in CASES for mode in MODES}

combined = []
for case in CASES:
    for mode in MODES:
        baseline = by_angle[11][case, mode]
        refined = by_angle[21][case, mode]
        assert baseline['primary_scoring'] == refined['primary_scoring']
        assert baseline['plateau_nodes'] == refined['plateau_nodes']
        for angle, source in ((11, baseline), (21, refined)):
            combined.append({
                'case': case, 'component': mode, 'angular_grid': f'{angle}x{angle}',
                'primary_scoring': source['primary_scoring'],
                'plateau_nodes': source['plateau_nodes'],
                **{field: source[field] for field in FIELDS},
            })

csv_path = ROOT / 'angle11_vs21_measured_errors.csv'
with csv_path.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=combined[0].keys())
    writer.writeheader()
    writer.writerows(combined)

lines = [
    '# Figure 9：11×11 与 21×21 角网格实测误差',
    '',
    '相对 FLUKA 的误差；ΔR、ΔW 单位为 mm，平台剂量误差单位为百分点（pp）。',
    'ΔR、ΔW 为 NEW-BFPn − FLUKA；每条曲线截负后按自身峰值归一化。',
    '230 MeV primary 按原 PDF 第二页约定，使用不含灾变损失的连续剂量计分。',
    '',
    '| 工况 | 分量 | 角网格 | ' + ' | '.join(HEADERS) + ' |',
    '|---|---|---:|' + '|'.join(['---:'] * len(FIELDS)) + '|',
]
for row in combined:
    label = f"{'水' if row['case'].startswith('water') else '骨'} {row['case'][-3:]} MeV"
    values = ' | '.join(f"{float(row[field]):+.3f}" for field in FIELDS)
    lines.append(f"| {label} | {row['component']} | {row['angular_grid']} | {values} |")
md_path = ROOT / 'angle11_vs21_measured_errors.md'
md_path.write_text('\n'.join(lines) + '\n')
print(csv_path)
print(md_path)
