"""Combine Figure 9 plots, measured grid errors, and the delta-beam plan."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pymupdf

ROOT = Path(__file__).resolve().parent / 'eq112_113_weak_reference_secondary'
ANGLE21 = ROOT / 'uv_four_case_angle21'
OUTPUT = ROOT / 'figure9_idd_uv_angle11_vs21_errors.pdf'
FIELDS = ('delta_r90_mm', 'delta_r80_mm', 'delta_r50_mm',
          'delta_w80_20_mm', 'plateau_mae_pp', 'plateau_rmse_pp', 'plateau_max_pp')
HEADERS = ('Case', 'Component', 'Angle', 'dR90', 'dR80', 'dR50',
           'dW80-20', 'Plateau MAE', 'Plateau RMSE', 'Plateau max')

with (ROOT / 'angle11_vs21_measured_errors.csv').open(newline='') as handle:
    source = list(csv.DictReader(handle))
assert len(source) == 16
rows = []
for item in source:
    case = item['case']
    rows.append([f'{case[:-3].title()} {case[-3:]}', item['component'],
                 item['angular_grid']] + [f'{float(item[field]):+.3f}' for field in FIELDS])

fig, ax = plt.subplots(figsize=(16, 10.4))
ax.set_position([0, 0, 1, 1])
ax.axis('off')
fig.text(.025, .965, 'Figure 9 | Measured IDD errors: 11x11 and 21x21 angular grids',
         fontsize=17, weight='bold', va='top')
fig.text(.025, .925,
         'All values are NEW-BFPn minus FLUKA. Range and width: mm; plateau errors: percentage points (pp).',
         fontsize=10.5, va='top')
table = ax.table(cellText=rows, colLabels=HEADERS, cellLoc='center',
                 colWidths=[.12, .095, .07, .089, .089, .089, .092, .105, .115, .105],
                 bbox=[.025, .115, .95, .765])
table.auto_set_font_size(False)
table.set_fontsize(9.4)
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor('#c8ced2')
    cell.set_linewidth(.55)
    if row == 0:
        cell.set_facecolor('#dfe6e9')
        cell.set_text_props(weight='bold')
    else:
        cell.set_facecolor('#f1f7f8' if source[row-1]['angular_grid'] == '11x11'
                            else '#fff5ef')
fig.text(.025, .075,
         'Each curve is clipped at zero and normalized to its own peak. '
         'For 230 MeV primary statistics, the continuous score excludes catastrophic loss, '
         'following the original PDF page 2 convention.',
         fontsize=9.2, va='top')

plan, plan_ax = plt.subplots(figsize=(16, 10.4))
plan_ax.set_position([0, 0, 1, 1])
plan_ax.axis('off')
plan.text(.045, .955, 'Figure 9 | Plan: angular diffusion with a delta incident beam',
          fontsize=18, weight='bold', va='top')
plan.text(.045, .912, 'Proposed diagnostic and implementation path  |  No change to the fixed baseline',
          fontsize=10.5, color='#4d626b', va='top')

def section(y, title, lines):
    plan.text(.045, y, title, fontsize=13.5, weight='bold', color='#087480', va='top')
    for index, line in enumerate(lines):
        plan.text(.055, y - .040 - .032 * index, line, fontsize=10.8, va='top')

section(.845, 'Why a subgrid representation is needed', [
    'With a 230 MeV water coefficient held fixed for 10 cm, the one-axis angular RMS is about 0.026.',
    'The 21x21 angular spacing is 0.091. A nodal delta and its narrow diffused core remain under-resolved.',
    'PCG convergence corrections changed the controlled water230 IDD by less than 2e-10 pp; solving',
    'the same coarse angular system more accurately does not address the unresolved angular core.',
])
section(.650, 'Proposed angular step: analytic heat kernel + smooth correction', [
    'Keep the incident beam as a true delta at u=v=0. Propagate its narrow core with the local heat kernel:',
    r'$G(u,v;x)=[2\pi s^2(x)]^{-1}\exp[-(u^2+v^2)/(2s^2(x))],\qquad s^2(x)=\int_0^x\rho\,\sigma_{\rm tr}(E(t))\,dt.$',
    'Evolve the smooth remainder on the existing angular mesh, including full-metric and boundary corrections.',
    'Use subcell quadrature or joint transverse-angle moments when coupling the core to transport, energy,',
    'secondary production, and dose; projecting it onto the same coarse nodes would lose its width again.',
])
section(.425, 'Validation sequence', [
    '1. Isolated angle step: same delta, mass and positivity checks; compare angular second moments with a fine reference.',
    '2. Add transverse transport: verify angular width, lateral width, and position-angle covariance.',
    '3. Add energy dependence and the Eq. (112)+(113) source/score; rerun water230 at 11x11 and 21x21.',
    '4. Compare raw peak, normalized IDD, plateau MAE/RMSE, and the UV angular moments against the fixed runs.',
])
plan.text(.045, .190, 'Decision criterion', fontsize=13.5, weight='bold', color='#087480', va='top')
plan.text(.055, .147,
          'Retain the delta incidence. Accept the method only if angular moments and IDD become stable under',
          fontsize=10.8, va='top')
plan.text(.055, .115,
          'angular refinement without spoiling mass balance or positivity. Lower FLUKA MAE is a separate test.',
          fontsize=10.8, va='top')
plan.text(.045, .045,
          'Status: proposal only. The heat-kernel method has not been integrated into the full solver.',
          fontsize=10, color='#4d626b', va='top')

fd_root = ROOT / 'centered_fd_bone230'
baseline_rows = {(item['angular_grid'], item['component']): item for item in source
                 if item['case'] == 'bone230'}
fd_rows = []
for angle in (11, 21):
    folder = fd_root / f'angle{angle}' / 'full'
    assert json.loads((folder / 'status.json').read_text())['complete']
    metrics = json.loads((folder / 'metrics.json').read_text())
    for component in ('primary', 'total'):
        original = baseline_rows[(f'{angle}x{angle}', component)]
        measured = metrics[component]
        assert measured['plateau_nodes'] == 299
        fd_rows.extend([
            [f'{angle}x{angle}', component, 'Q1 full metric + PCG',
             f"{float(original['plateau_mae_pp']):.3f}",
             f"{float(original['plateau_rmse_pp']):.3f}"],
            [f'{angle}x{angle}', component, 'Centered FD + DST-I',
             f"{measured['plateau_mae_pp']:.3f}",
             f"{measured['plateau_rmse_pp']:.3f}"],
        ])

fd_fig, fd_ax = plt.subplots(figsize=(16, 10.4))
fd_ax.set_position([0, 0, 1, 1])
fd_ax.axis('off')
fd_fig.text(.045, .955, 'Bone 230 MeV | Centered-difference angular step',
            fontsize=18, weight='bold', va='top')
fd_fig.text(.045, .910,
            'Full coupled runs: 2000 depth steps, 500 energy groups, 14x14 lateral cells; angular grids 11x11 and 21x21.',
            fontsize=10.6, va='top')
fd_table = fd_ax.table(
    cellText=fd_rows,
    colLabels=('Angular grid', 'Dose', 'Angular method', 'Plateau MAE (pp)', 'Plateau RMSE (pp)'),
    cellLoc='center', colWidths=(.16, .13, .31, .20, .20),
    bbox=(.045, .43, .91, .40))
fd_table.auto_set_font_size(False)
fd_table.set_fontsize(10.5)
for (row, col), cell in fd_table.get_celld().items():
    cell.set_edgecolor('#c8ced2')
    cell.set_linewidth(.6)
    if row == 0:
        cell.set_facecolor('#dfe6e9')
        cell.set_text_props(weight='bold')
    elif fd_rows[row - 1][2] == 'Centered FD + DST-I':
        cell.set_facecolor('#e7f3f4')
    else:
        cell.set_facecolor('#f5f5f5')

fd_fig.text(.045, .365,
            'The centered step uses the BFPn_GPU five-point Laplacian, zero-boundary DST-I modes and a CN multiplier.',
            fontsize=10.7, va='top')
fd_fig.text(.045, .330,
            'Both angular coefficients, psi1 and psi2, use this step. The fixed baseline source and runs were not changed.',
            fontsize=10.7, va='top')
fd_fig.text(.045, .275,
            'At each grid the centered-difference result is closer to FLUKA, but MAE and RMSE increase from 11x11 to 21x21.',
            fontsize=10.7, weight='bold', va='top')
fd_fig.text(.045, .235,
            'This comparison changes the angular operator as well as the solver: the five-point Laplacian omits the',
            fontsize=10.7, va='top')
fd_fig.text(.045, .205,
            'variable projected-angle metric of the Q1 operator. Lower FLUKA error does not establish grid convergence.',
            fontsize=10.7, va='top')
fd_fig.text(.045, .125,
            'Scoring: both curves clipped at zero and normalized to their own peaks; 299 entrance-plateau nodes.',
            fontsize=10.2, va='top')
fd_fig.text(.045, .095,
            '230 MeV primary uses continuous dose without catastrophic-loss scoring; total uses primary + secondary.',
            fontsize=10.2, va='top')
fd_fig.text(.045, .045,
            'Sources: centered_fd_bone230/angle11/full and angle21/full (metrics.json, run_manifest.json, dose audit).',
            fontsize=9.6, color='#4d626b', va='top')

with TemporaryDirectory() as temp:
    table_pdf = Path(temp) / 'table.pdf'
    plan_pdf = Path(temp) / 'delta_plan.pdf'
    fd_pdf = Path(temp) / 'centered_fd.pdf'
    fig.savefig(table_pdf)
    plt.close(fig)
    plan.savefig(plan_pdf)
    plt.close(plan)
    fd_fig.savefig(fd_pdf)
    plt.close(fd_fig)
    combined = pymupdf.open()
    with pymupdf.open(ANGLE21 / 'idd_4cases.pdf') as idd:
        assert len(idd) == 2
        combined.insert_pdf(idd, from_page=0, to_page=0)
    with pymupdf.open(ANGLE21 / 'uv_total_4x5_zoom.pdf') as uv:
        assert len(uv) == 1
        combined.insert_pdf(uv)
    with pymupdf.open(table_pdf) as errors:
        assert len(errors) == 1
        combined.insert_pdf(errors)
    with pymupdf.open(plan_pdf) as proposed_method:
        assert len(proposed_method) == 1
        combined.insert_pdf(proposed_method)
    with pymupdf.open(fd_pdf) as centered_fd:
        assert len(centered_fd) == 1
        combined.insert_pdf(centered_fd)
    assert len(combined) == 5
    combined.set_metadata({'title': 'Figure 9: IDD, UV dose, angular-grid errors, delta-beam plan, and centered FD trial',
                           'subject': '21x21 IDD and UV; 11x11 and 21x21 errors; delta-beam plan; bone230 centered FD angular trial'})
    combined.save(OUTPUT, garbage=4, deflate=True)
    combined.close()
print(OUTPUT)
