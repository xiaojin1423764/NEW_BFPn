"""Build one reviewable PDF from existing convergence data and diagnostic reports.

No transport runs, physical inputs, or source PDFs are changed. Run from anywhere:
    verification/figure9/venv/bin/python verification/figure9/build_convergence_dossier.py
"""
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
from scipy.optimize import brentq

BASE = Path(__file__).resolve().parent
OUT = BASE / 'convergence_dossier'
DE = BASE / 'water230_depth_energy_order_angle11/dose_vs_fluka'
ANG = BASE / 'water230_angle_idd_convergence'
COMBINED_GRID = BASE / 'results/water230-nx2000-ng1000-angle11-yz20-pcg-barrier'
EQ = 'eq112_113_weak_reference_secondary'
COMPONENTS = ['total', 'primary_continuous', 'primary_eq108', 'secondary_eq109']
LABELS = {'total': 'Total (Eq.108+109)', 'total_eq108_109': 'Total (Eq.108+109)',
          'primary_continuous': 'Primary continuous', 'primary_eq108': 'Primary Eq.108',
          'secondary_eq109': 'Secondary Eq.109'}

# Each source is included in full; historical backups and incomplete IDDs are excluded.
SECTIONS = [
    ('深度与能量网格', '固定均匀11×11角网格；剂量误差和psi误差采用各自明示的范数。', [
        ('深度/能量 IDD 与对 FLUKA 的误差', 'water230_depth_energy_order_angle11/dose_vs_fluka/idd_and_errors.pdf'),
        ('psi1、psi2 深度/能量自收敛', 'water230_depth_energy_order_angle11/psi_depth_energy_order.pdf'),
        ('深度/能量加密与峰区检查', 'water230_depth_energy_order_angle11/peak_refinement_audit/peak_refinement.pdf'),
    ]),
    ('均匀角网格与求解方法', '完整11/21/41 IDD、积分psi自收敛，以及PCG/Galerkin和材料对照。', [
        ('Water230 完整11/21/41 IDD', 'water230_angle_idd_convergence/angle_idd_convergence.pdf'),
        ('Water230 PCG：Eq.(25)角度自收敛', f'{EQ}/water230_pcg_psi_order/eq25_angular_convergence/eq25_angular_convergence.pdf'),
        ('Water230 Galerkin：Eq.(25)角度自收敛', f'{EQ}/water230_galerkin_psi_order/eq25_angular_convergence/eq25_angular_convergence.pdf'),
        ('Bone230 PCG：Eq.(25)角度自收敛', f'{EQ}/bone230_pcg_psi_order/eq25_angular_convergence/eq25_angular_convergence.pdf'),
        ('Water230 PCG/Galerkin 收敛汇总', f'{EQ}/water230_pcg_galerkin_convergence_summary.pdf'),
        ('Water230 PCG/Galerkin 收敛曲线', f'{EQ}/water230_pcg_galerkin_convergence_loglog.pdf'),
        ('11/21网格PCG/Galerkin psi矩比较', f'{EQ}/pcg_galerkin_bone_water230_moments/analysis/pcg_galerkin_11_vs21.pdf'),
        ('Water100 11/21网格加密对照', f'{EQ}/full_metric_four_cases_angle21/water100_analysis/angle11_vs21_refinement.pdf'),
        ('Figure9：四种材料/能量的IDD及角分布误差', f'{EQ}/figure9_idd_uv_angle11_vs21_errors.pdf'),
    ]),
    ('Dose公式与关闭角度步对照', '两种dose计分读取同一psi；这些配对实验都使用旧T。', [
        ('Water230/100：旧T、11/21网格、两种dose公式', 'dose_formula_matrix_water/idd_comparison.pdf'),
        ('Water230 11网格：仅dose取小角近似', 'small_angle_dose_water230_angle11/idd_comparison.pdf'),
        ('关闭角度步：Water230/100 primary-only', 'noangle_primary_grid/idd_comparison.pdf'),
        ('关闭角度步：Water230完整模型', 'noangle_grid_dose/water230_partial/idd_comparison.pdf'),
    ]),
    ('与 BFPn-GPU 的psi和角度solver比较', '首轮psi对照用匹配实测T/sigma；逐层替换回到旧T。两批数据不能逐项相减。', [
        ('两项目psi1、psi2和积分口径', 'cross_project_psi/psi_comparison.pdf'),
        ('相同矩阵PCG/DST与√q路径耦合分离', 'angle_solver_bridge/angle_solver_bridge.pdf'),
    ]),
    ('角分辨率、路径历史与非均匀网格', '隔离primary机制实验与完整primary/secondary运行分列；非均匀结果作历史对照。', [
        ('角网格如何改变峰形与路径波动', 'water230_angle_peak_mechanism/angle_peak_mechanism.pdf'),
        ('61网格、角时间步与角域截断', 'water230_angle_peak_resolution/angle_peak_resolution.pdf'),
        ('中心加密网格与高阶角矩', 'water230_angle_peak_nonuniform/angle_peak_nonuniform.pdf'),
        ('中心加密primary-only完整深度曲线', 'water230_nonuniform_primary_verified/primary_comparison.pdf'),
        ('非均匀41完整模型IDD', 'water230_nonuniform_full_angle41/idd_comparison.pdf'),
        ('经独立验证的非均匀完整模型复查', 'water230_nonuniform_full_verified/full_comparison.pdf'),
    ]),
]


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def page_count(path):
    info = subprocess.check_output(['pdfinfo', str(path)], text=True)
    return int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1))


def order(e1, e2, angle=False):
    if not angle:
        return float(np.log2(e1 / e2))
    h = np.array([2/12, 2/22, 2/42])
    return float(brentq(lambda p: (h[0]**p-h[1]**p)/(h[1]**p-h[2]**p)-e1/e2, -10, 20))


def fmt(x, n=4):
    return f'{float(x):.{n}f}'


def pair(a, b, n=4):
    return f'{fmt(a,n)} / {fmt(b,n)}'


def setup_font():
    font_path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fontManager.addfont(str(font_path))
    plt.rcParams.update({'font.family': FontProperties(fname=str(font_path)).get_name(),
                         'font.size': 11, 'axes.unicode_minus': False,
                         'pdf.fonttype': 42})


def page(title, subtitle=''):
    fig = plt.figure(figsize=(13.5, 9))
    fig.text(.055, .935, title, fontsize=21, color='#17354e', weight='bold')
    fig.text(.055, .887, subtitle, fontsize=10, color='#465565')
    fig.text(.055, .027, 'new-bfpn | 收敛、误差与角度求解诊断汇编 | 2026-12-08', fontsize=9, color='#687781')
    return fig


def notes(fig, lines, top=.80, size=12, step=.075):
    for i, line in enumerate(lines):
        fig.text(.06, top-i*step, line, fontsize=size, va='top', linespacing=1.6)


def table(fig, headers, rows, bbox=(.055, .22, .89, .60), size=10, widths=None):
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    t = ax.table(cellText=rows, colLabels=headers, cellLoc='center', colLoc='center',
                 bbox=bbox, colWidths=widths)
    t.auto_set_font_size(False); t.set_fontsize(size)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor('#d9e0e5')
        if r == 0:
            cell.set_facecolor('#17354e'); cell.set_text_props(color='white', weight='bold')
        elif r % 2:
            cell.set_facecolor('#f0f5f8')
    return t


def save(pdf, fig):
    pdf.savefig(fig); plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    setup_font()
    metric_rows = read_csv(DE/'metrics.csv')
    curves = np.genfromtxt(DE/'curves_common_grid.csv', delimiter=',', names=True)
    angles = read_csv(ANG/'fluka_errors.csv')
    angle_self = read_csv(ANG/'idd_self_convergence.csv')
    stored = read_json(DE/'mae_rmse_self_convergence.json')
    psi_de = read_json(BASE/'water230_depth_energy_order_angle11/summary.json')
    psi_angle = read_json(BASE/f'{EQ}/water230_pcg_psi_order/eq25_angular_convergence/summary.json')
    limit = read_json(DE/'depth_limit_extrapolation.json')
    combined_status = read_json(COMBINED_GRID/'status.json')
    combined = read_json(COMBINED_GRID/'comparison.json')
    assert combined_status['complete'] and combined_status['phase'] == 'complete'
    assert combined['validation'] == 'All checks passed' and combined['pcg_barrier_fix']
    assert combined['grid'] == dict(nx=2000, ng=1000, nmu=11, nom=11, ny=20, nz=20)
    for audit in combined['pcg_audits']:
        assert all(int(audit[k]) == 0 for k in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'))
    combined_rows = [next(r for r in combined['metrics']
                         if r['component'] == 'total_eq108_109' and r['sampling'] == sampling)
                     for sampling in ('common_500_nodes', 'native_2000_nodes')]
    for name, sha in combined['output_sha256'].items():
        assert digest(COMBINED_GRID/name) == sha, name
    experiments = {'depth': [(1000, 500), (2000, 500), (4000, 500)],
                   'energy': [(500, 500), (500, 1000), (500, 2000)]}
    self_rows = []
    # Independently recalculate all depth/energy MAE/RMSE and adjacent self-errors.
    for direction, grids in experiments.items():
        for comp in COMPONENTS:
            ys = [curves[f'{direction}_nx{nx}_ng{ng}_{comp}_normalized'] for nx, ng in grids]
            for (nx, ng), y in zip(grids, ys):
                row = next(r for r in metric_rows if r['direction']==direction and r['component']==comp
                           and int(r['nx'])==nx and int(r['ng'])==ng and r['sampling']=='common_500_nodes')
                d = 100*(y-curves['fluka_'+comp])
                np.testing.assert_allclose([np.mean(abs(d)), np.sqrt(np.mean(d*d))],
                    [float(row['full_mae_pp']), float(row['full_rmse_pp'])], rtol=1e-10, atol=1e-10)
            ds = [100*(a-b) for a,b in zip(ys[:-1], ys[1:])]
            maes = [float(np.mean(abs(d))) for d in ds]
            rmses = [float(np.sqrt(np.mean(d*d))) for d in ds]
            self_rows.append(dict(direction=direction, component=comp,
                self_mae_coarse_medium_pp=maes[0], self_mae_medium_fine_pp=maes[1],
                self_rmse_coarse_medium_pp=rmses[0], self_rmse_medium_fine_pp=rmses[1],
                p_mae=order(*maes), p_rmse=order(*rmses)))
            if comp == 'total':
                for key, vals in [('mae',maes),('rmse',rmses)]:
                    np.testing.assert_allclose(vals,stored[direction]['dose_curve_self_difference'][key]['adjacent_curve_errors_pp'],atol=1e-10)
    with (OUT/'depth_energy_self_errors.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(self_rows[0])); writer.writeheader(); writer.writerows(self_rows)

    summary_path = OUT/'summary_pages.pdf'
    with PdfPages(summary_path, metadata={'Title':'深度/能量/角度收敛与FLUKA误差汇总', 'Author':'new-bfpn verification'}) as pdf:
        fig = page('怎样理解这些收敛与误差', '范围：已有完整运行和已有诊断图；不新增输运计算或物理修正。')
        notes(fig, [
            '1. 深度、能量、角度加密后，Total IDD 的相邻计算曲线自差均减小。',
            '2. 同时，对 FLUKA 的 Total MAE/RMSE 在这些序列中增大；\n    自收敛说明趋向离散方程的稳定结果，不能保证该结果等于 FLUKA。',
            '3. dose 取小角近似后，Water230 的11→21误差增大仍存在。\n    这约束了显式角因子的作用，尚未排除两种dose公式共有的计分问题。',
            '4. 关闭角度步后，Water230 primary 的11/21结果重合，Total只微变。\n    角度演化及其与能量推进的耦合，是该网格敏感性的关键环节。',
            '5. 与旧项目比较：相同矩阵下 PCG/DST 重合；离轴 sqrt(q) 路径耦合产生主谱差。\n    这是两模型差异的归因，尚不能把它等同于“已找到对 FLUKA 的全部误差来源”。',
        ], top=.81, step=.127, size=12)
        save(pdf, fig)

        fig = page('误差与阶数：三个量必须分开', '所有摘要数值由原始CSV/JSON读取；深度/能量误差另由已有共同网格曲线复算校验。')
        notes(fig, [
            'A. 对 FLUKA 的误差：MAE = mean(abs(D-F))，RMSE = sqrt(mean((D-F)^2))。\n    下表的归一化D/F均以100为峰值，单位为百分点pp。',
            'B. 计算曲线自差：将F换成另一层网格的计算曲线；\n    它描述离散结果彼此多近，与A不是同一个误差。',
            'C. 对 FLUKA 的误差标量自稳定：比较相邻MAE或RMSE变化量。\n其拟合阶可以为正，但MAE/RMSE本身仍可上升。',
            '深度/能量每次步长减半：p=log2(e_coarse-medium/e_medium-fine)。\n角网格 h=2/(N+1)：按实际h解 e12/e23=(h1^p-h2^p)/(h2^p-h3^p)。',
            'psi系数：先在横向与角度积分，再取能量/深度差的Eq.(25)范数；\n不截负、不峰归一。它不是完整相空间范数，也不是IDD的MAE/RMSE。',
        ], top=.81, step=.13, size=12)
        save(pdf, fig)

        fig = page('Total：深度/能量/角度三方向的自收敛', '每格为MAE / RMSE；pp。各方向固定的其他网格不同，不能据此排列三种误差的绝对大小。')
        rows=[]
        for direction, label in [('depth','深度 Nx1000/2000/4000'),('energy','能量 Ng500/1000/2000')]:
            r=next(r for r in self_rows if r['direction']==direction and r['component']=='total')
            rows.append([label,pair(r['self_mae_coarse_medium_pp'],r['self_rmse_coarse_medium_pp']),
                         pair(r['self_mae_medium_fine_pp'],r['self_rmse_medium_fine_pp']),pair(r['p_mae'],r['p_rmse'],3)])
        ar=[r for r in angle_self if r['component']=='total_eq108_109']
        rows.append(['角度 N11/21/41',pair(ar[0]['self_MAE_pp'],ar[0]['self_RMSE_pp']),
                     pair(ar[1]['self_MAE_pp'],ar[1]['self_RMSE_pp']),
                     pair(ar[0]['observed_order_from_MAE'],ar[0]['observed_order_from_RMSE'],3)])
        table(fig,['加密方向','粗→中曲线自差','中→细曲线自差','有效阶 p'],rows,bbox=(.055,.48,.89,.33),size=12,widths=[.30,.25,.25,.20])
        notes(fig,['深度：Ng=500、角11×11；能量：Nx=500、角11×11；角度：Nx=2000、Ng=500。',
                   '深度/能量采用相同500深度点；角度采用相同2000深度点；各曲线按原生峰归一。',
                   '三个层级只给出有效自收敛阶，尚不能证明渐近阶或三方向联合极限。'],top=.39,step=.075,size=11)
        save(pdf,fig)

        fig = page('Total：对 FLUKA 的误差及误差标量的稳定阶', '每格为MAE / RMSE（pp）。右列用误差标量的相邻变化拟合；它不表示误差趋于0。')
        rows=[]
        for direction,label in [('depth','深度1000/2000/4000'),('energy','能量500/1000/2000')]:
            s=stored[direction]['common_500_nodes']
            ma=s['full_mae_pp']; rm=s['full_rmse_pp']
            rows.append([label,*[pair(a,b) for a,b in zip(ma['values'],rm['values'])],pair(ma['observed_order'],rm['observed_order'],3)])
        ars=[r for r in angles if r['component']=='total_eq108_109']
        ma=[float(r['mae_vs_fluka_pp']) for r in ars]; rm=[float(r['rmse_vs_fluka_pp']) for r in ars]
        scalar_angle_orders=[order(*abs(np.diff(v)),angle=True) for v in [ma,rm]]
        rows.append(['角度11/21/41',*[pair(a,b) for a,b in zip(ma,rm)],pair(*scalar_angle_orders,3)])
        table(fig,['方向','粗网格','中网格','细网格','标量稳定阶'],rows,bbox=(.055,.49,.89,.32),size=11,widths=[.25,.19,.19,.19,.18])
        notes(fig,['三个方向都是相邻变化减小，但误差值上升。正的“稳定阶”不能解释为逼近FLUKA的阶。',
                   '深度Nx2000：共同500点为0.7385/0.9162；原生2000点为0.7415/0.9206。',
                   '后一数值与角度11网格基线一致；微小差别源于采样点，不是不同物理设置。'],top=.445,step=.055,size=11)
        fig.text(.06,.265,'新增组合网格（2026-12-09）：Total 对 FLUKA 的误差',
                 fontsize=12,weight='bold',color='#17354e')
        table(fig,['Nx / Ng / 角度 / yz','采样口径','MAE (pp)','RMSE (pp)'],
              [['2000 / 1000 / 11×11 / 20×20',
                '共同500点' if r['sampling']=='common_500_nodes' else '原生2000点',
                fmt(r['mae_pp'],6),fmt(r['rmse_pp'],6)] for r in combined_rows],
              bbox=(.055,.135,.89,.11),size=10,widths=[.40,.24,.18,.18])
        notes(fig,['Water230长方体40×8×8 cm；旧T、FLUKA S；仅修复PCG同步，完整2000步验证通过。',
                   '原基线Ng=500、yz=14×14；本次同时改变能量与横向网格，不计入上表单方向稳定阶。'],
              top=.112,step=.035,size=9.5)
        fig.texts[2].set_text('new-bfpn | 收敛、误差与角度求解诊断汇编 | 第7页补充：2026-12-09')
        save(pdf,fig)

        for direction,title in [('depth','深度网格'),('energy','能量网格')]:
            fig=page(f'{title}：各分量对 FLUKA 的 MAE/RMSE', '共同500深度点；0<x≤40 cm；各曲线截负并按原生峰归一，无深度平移。')
            rows=[]
            for comp in COMPONENTS:
                for nx,ng in experiments[direction]:
                    r=next(r for r in metric_rows if r['direction']==direction and r['component']==comp and int(r['nx'])==nx and int(r['ng'])==ng and r['sampling']=='common_500_nodes')
                    rows.append([LABELS[comp],str(nx),str(ng),pair(r['full_mae_pp'],r['full_rmse_pp']),pair(r['plateau_mae_pp'],r['plateau_rmse_pp'])])
            table(fig,['分量','Nx','Ng','全域 MAE / RMSE pp','平台 MAE / RMSE pp'],rows,bbox=(.055,.16,.89,.66),size=10)
            notes(fig,['平台定义沿用原报告：0<x<6 cm，并受参考近端半高位置和参考剂量>10%限制。',
                       'Secondary参考为FLUKA total−primary，并非独立输运代次计分；其自身峰归一误差需谨慎解读。'],top=.12,step=.045,size=9.5)
            save(pdf,fig)

            fig=page(f'{title}：所有分量的 IDD 曲线自差', '同一500点、同一峰归一口径。只计算曲线之间的差，不使用FLUKA。')
            rows=[]
            for r in self_rows:
                if r['direction']==direction:
                    rows.append([LABELS[r['component']],pair(r['self_mae_coarse_medium_pp'],r['self_rmse_coarse_medium_pp']),pair(r['self_mae_medium_fine_pp'],r['self_rmse_medium_fine_pp']),pair(r['p_mae'],r['p_rmse'],3)])
            table(fig,['分量','粗→中 MAE / RMSE pp','中→细 MAE / RMSE pp','p(MAE) / p(RMSE)'],rows,bbox=(.055,.38,.89,.43),size=11,widths=[.28,.25,.25,.22])
            notes(fig,['本页全部值从curves_common_grid.csv复算；Total另与已有自收敛JSON交叉校验。',
                       'Primary continuous与含灾变损失的Primary Eq.108是两种计分定义，不能混称。'],top=.28,step=.08,size=11)
            save(pdf,fig)

        fig=page('深度分区误差与固定11角网格的深度极限估计', '先对Nx2000/4000原始dose逐点Richardson外推，再截负、峰归一并比较；并非联合网格极限。')
        rows=[[LABELS[r['component']],fmt(r['assumed_order'],3),pair(r['mae_pp'],r['rmse_pp'])] for r in limit['extrapolated_limit_metrics']]
        table(fig,['分量','外推假设p','外推对FLUKA MAE / RMSE pp'],rows,bbox=(.055,.56,.89,.25),size=10)
        rows=[[LABELS[r['component']],r['depth_band_cm'],fmt(r['signed_mean_pp']),pair(r['mae_pp'],r['rmse_pp'])] for r in limit['extrapolated_error_by_depth_band'] if r['assumed_order']==2 and r['component']=='total_eq108_109']
        table(fig,['p=2的Total','深度区间 cm','残差有符号均值 pp','MAE / RMSE pp'],rows,bbox=(.055,.20,.89,.28),size=10)
        notes(fig,['固定11×11、Ng500的估计极限仍有约0.769/0.947 pp偏差；继续缩深度步不足以消除它。',
                   '全局阶不保证逐点同阶；三层外推只是估计，不能代替独立参考和联合加密。'],top=.14,step=.055,size=10)
        save(pdf,fig)

        fig=page('psi1、psi2：深度/能量/角度的自收敛阶', 'Eq.(25)式积分系数差；非IDD MAE/RMSE。误差绝对数值只在同一行的两个比较中解释。')
        rows=[]
        for r in psi_de['main_results']:
            rows.append(['深度' if r['direction']=='depth' else '能量',r['component'],fmt(r['error_coarse_medium'],6),fmt(r['error_medium_fine'],6),fmt(r['order'],3)])
        for r in psi_angle['full_depth_results']:
            rows.append(['角度',r['component'],fmt(r['error_11_21'],6),fmt(r['error_21_41'],6),fmt(r['observed_order_actual_spacing'],3)])
        table(fig,['方向','系数','粗→中 Eq.(25)差','中→细 Eq.(25)差','有效p'],rows,bbox=(.055,.37,.89,.44),size=11)
        notes(fig,['深度：相同1000个粗深度点；能量：精确限制到同一500单元P1基。',
                   'psi2是局部能量坐标的线性系数，跨能量网格必须投影；不能直接逐组编号比较。',
                   '角度积分在取绝对值之前完成，可能发生抵消；此处的阶不代表完整相空间误差阶。'],top=.29,step=.08,size=11)
        save(pdf,fig)

        fig=page('均匀11/21/41角网格：全域与平台误差', 'Water230；旧T、Nx2000、Ng500、14×14横向网格；各曲线截负后独立按原生峰归一，单位pp。')
        rows=[]
        for comp in ['total_eq108_109','primary_eq108','secondary_eq109','primary_continuous']:
            for n in [11,21,41]:
                r=next(r for r in angles if r['component']==comp and int(r['angle'])==n)
                rows.append([LABELS[comp],f'{n}×{n}',pair(r['mae_vs_fluka_pp'],r['rmse_vs_fluka_pp']),
                             pair(r['plateau_mae_pp'],r['plateau_rmse_pp']),r['plateau_nodes']])
        table(fig,['分量','角网格','全域 MAE / RMSE','平台 MAE / RMSE','平台点数'],rows,
              bbox=(.055,.30,.89,.53),size=10,widths=[.25,.12,.25,.25,.13])
        notes(fig,['全域：0<x≤40 cm，共2000点。平台：0<x<min(6 cm, FLUKA近端P50)，且参考剂量>10%。',
                   '平台与全域使用同一峰值归一化；不在平台内重新归一化。Primary Eq.108保留灾变移除项。',
                   'Secondary参考为FLUKA total−primary；自身峰归一后的误差不等于其对Total的误差贡献。',
                   '角度曲线自差与有效阶见后附专题；本页数值另存angle_fluka_errors.csv。'],top=.255,step=.048,size=10)
        save(pdf,fig)

        fig=page('Dose计分与关闭角度步：受控对照', '这两类实验均用旧T；dose配对读取相同psi，关闭角度步实验用均匀角网格。')
        rows=[]
        dose=read_csv(BASE/'dose_formula_matrix_water/metrics.csv')
        for case in ['water230','water100']:
            for comp in ['total_eq108_109','primary_continuous']:
                for score in ['full_angular','small_angle_score_only']:
                    rr=[r for r in dose if r['case']==case and r['component']==comp and r['score']==score]
                    rows.append([case,LABELS[comp],'完整' if score=='full_angular' else '仅dose q=1',*[pair(r['mae_pp'],r['rmse_pp']) for r in rr]])
        table(fig,['算例','分量','计分','11 MAE / RMSE','21 MAE / RMSE'],rows,bbox=(.055,.43,.89,.39),size=10)
        rr=read_csv(BASE/'noangle_grid_dose/water230_partial/angle_on_off_comparison.csv')
        rows=[[LABELS[r['component']],r['angle_step'],pair(r['mae_11_pp'],r['rmse_11_pp']),pair(r['mae_21_pp'],r['rmse_21_pp'])] for r in rr]
        table(fig,['Water230完整模型','角度步','11 MAE / RMSE','21 MAE / RMSE'],rows,bbox=(.055,.12,.89,.24),size=10)
        fig.text(.06,.075,'Water100完整no-angle 21网格在第300步停止，不纳入完整IDD；primary-only两网格已完整完成。',fontsize=9)
        save(pdf,fig)

        fig=page('BFPn-GPU对照：能说明什么', '两项目匹配方程/输入的相互验证，与相对FLUKA的绝对验证是两个问题。')
        notes(fig,[
            '首轮cross_project_psi：相同实测T/sigma、41均匀网格。\n关闭角度步时psi1/psi2全深度相对L1差约8.54e-7/9.99e-7，均在旧文本输出舍入界内。',
            '后续angle_solver_bridge：九组完整Water230控制，全部回到旧T。\n相同五点矩阵和能量因子1时，PCG与旧DST完整输运在旧输出精度内重合。',
            '32.56 cm，保留旧五点矩阵、只恢复sqrt(q)能量推进：\npsi1/psi2谱相对L1差9.164%/14.795%；原两模型对比为9.139%/14.843%。',
            '独立角步骤测试：相同矩阵PCG/DST最大相对L2差约1.37e−11。\n这些结果不支持继续把主差归咎于PCG容差，但也不证明完整模型已匹配FLUKA。',
            'sqrt(q)=ds/dx是现有几何路径因子；不能为两项目重合而直接删掉。\n继续检查离轴路径重标度、S/T/损失缩放、角高阶矩和独立参考，再判断是否需要修复。',
        ],top=.81,step=.13,size=12)
        save(pdf,fig)

        fig=page('已有分辨率改进的结果与尚未解决的问题', '保留原角域、原S/T/loss和√q耦合；机制对照不作为额外物理修正。')
        notes(fig,[
            '均匀角网格的二阶角矩较早稳定，但四阶矩和累计路径波动更敏感。\n精确时间角扩散中也有粗网格长跳跃；两半步CN的影响明显更小。',
            '中心加密在保留宽角尾部的同时改善窄角分辨率。\nprimary隔离模型峰高的41→61变化：均匀约0.153%，alpha=3约0.0203%。',
            '完整非均匀41模型仍未降低对FLUKA的归一化Total误差：\nMAE/RMSE约1.6642/1.9081 pp；均匀41历史值约1.5654/1.8020 pp。',
            '该历史完整对比同时含secondary非均匀适配及截负处理差异，不能当作纯网格差。\n角分辨率改善与模型/计分偏差需要分别验证；不能以更低FLUKA误差选择一个更粗的网格。',
            '汇编保存了dose公式、角度步开关、PCG/DST、域宽和非均匀网格的证据。\n当前尚不能声称已经定位并修复全部FLUKA偏差，也没有对新T补做实验。',
        ],top=.81,step=.13,size=12)
        save(pdf,fig)

    summary_n=page_count(summary_path)
    # Front matter is three pages (cover + two contents pages).
    next_page=4+summary_n
    sections=[]
    merge_paths=[]
    for index,(title,note,entries) in enumerate(SECTIONS,1):
        separator=OUT/f'section_{index:02d}.pdf'
        with PdfPages(separator) as pdf:
            fig=page(f'{index:02d}  {title}', note)
            notes(fig,[f'{j}. {label}' for j,(label,_) in enumerate(entries,1)],top=.80,step=.059,size=12)
            save(pdf,fig)
        section=dict(title=title,start_page=next_page,entries=[])
        merge_paths.append(separator); next_page+=1
        for label,rel in entries:
            source=BASE/rel
            count=page_count(source)
            section['entries'].append(dict(title=label,path=rel,start_page=next_page,
                end_page=next_page+count-1,pages=count,sha256=digest(source)))
            merge_paths.append(source); next_page+=count
        section['end_page']=next_page-1
        sections.append(section)

    front=OUT/'front_matter.pdf'
    with PdfPages(front,metadata={'Title':'深度、能量与角度网格收敛 / FLUKA误差 / BFPn-GPU比较', 'Author':'new-bfpn'}) as pdf:
        fig=page('网格收敛、FLUKA误差与角度求解诊断汇编', 'Water230为主；附Water100、Bone230及BFPn-GPU受控对照 | 2026-12-08')
        notes(fig,['深度 / 能量 / 角度：MAE、RMSE、自收敛差值及有效阶',
                   '同一psi的两种dose计分；角度步开/关；psi1、psi2和PCG/DST交叉验证',
                   '角分辨率、路径波动、非均匀网格与完整IDD的已有结果',
                   f'全册 {next_page-1} 页；摘要 {summary_n} 页；专题原图 {sum(len(s[2]) for s in SECTIONS)} 份。',
                   '配套：sources_and_pages.csv记录来源与页码，manifest.json记录SHA256。',
                   '范围说明：以旧T的受控加密为主；首轮两项目psi对照单独注明其匹配实测T。\n完整保留所选专题PDF；不纳入中止运行的局部IDD或旧版备份。'],top=.78,step=.105,size=13)
        save(pdf,fig)
        for half,selection in enumerate([sections[:3],sections[3:]],1):
            fig=page(f'目录 {half}/2', '下列页码指本合并PDF中的物理页码；每份专题原图均完整收入。')
            y=.82
            if half==1:
                fig.text(.065,y,f'综合摘要、误差定义、深度/能量/角度表与诊断结论   ……   4–{3+summary_n}',fontsize=12,color='#17354e')
                y-=.06
            for s in selection:
                fig.text(.06,y,f'{s["title"]}   ……   {s["start_page"]}–{s["end_page"]}',fontsize=12,weight='bold',color='#17354e'); y-=.043
                for e in s['entries']:
                    fig.text(.08,y,f'{e["title"]}   ……   {e["start_page"]}–{e["end_page"]}',fontsize=9.5);y-=.030
                y-=.022
            save(pdf,fig)
    final=OUT/'convergence_and_error_report.pdf'
    subprocess.run(['pdfunite',str(front),str(summary_path),*[str(p) for p in merge_paths],str(final)],check=True)
    assert page_count(final)==next_page-1
    sources=[e for s in sections for e in s['entries']]
    with (OUT/'sources_and_pages.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(sources[0]));writer.writeheader();writer.writerows(sources)
    data_sources=[DE/'metrics.csv',DE/'curves_common_grid.csv',DE/'mae_rmse_self_convergence.json',
                  DE/'depth_limit_extrapolation.json',ANG/'fluka_errors.csv',ANG/'idd_self_convergence.csv',
                  BASE/'water230_depth_energy_order_angle11/summary.json',
                  BASE/f'{EQ}/water230_pcg_psi_order/eq25_angular_convergence/summary.json',
                  BASE/'dose_formula_matrix_water/metrics.csv',
                  BASE/'noangle_grid_dose/water230_partial/angle_on_off_comparison.csv',
                  *[COMBINED_GRID/name for name in ('comparison.json','metrics.csv','status.json','run_manifest.json')]]
    manifest=dict(output=final.name,pages=page_count(final),summary_pages=summary_n,
                  source_pdf_count=len(sources),sections=sections,
                  summary_data_sha256={str(p.relative_to(BASE)):digest(p) for p in data_sources},
                  output_sha256=digest(final),
                  validation='Recomputed all common-500-node depth/energy MAE/RMSE; recomputed all component IDD self-differences; checked total self-errors against prior JSON; verified final page count.',
                  angular_scalar_metric_orders=dict(mae=scalar_angle_orders[0],rmse=scalar_angle_orders[1]),
                  page7_combined_grid=dict(source=str(COMBINED_GRID.relative_to(BASE)),
                      grid=combined['grid'],metrics=combined_rows,
                      validation=combined['validation'],pcg_barrier_fix=True))
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    with (OUT/'angle_fluka_errors.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(angles[0]));writer.writeheader();writer.writerows(angles)
    readme=['# 网格收敛、FLUKA误差与角度求解诊断汇编','',
            f'主文件：[convergence_and_error_report.pdf](convergence_and_error_report.pdf)，共{manifest["pages"]}页，收入{len(sources)}份专题PDF。','',
            '摘要含：深度/能量/角度的对FLUKA MAE/RMSE、曲线自差、误差标量的稳定阶、psi1/psi2阶、深度区间误差和深度极限估计。',
            '所有深度/能量共同500点误差已从已有曲线复算，与原metrics.csv一致；没有重跑GPU或改变物理输入。','',
            '第7页补充2026-12-09已完成的组合网格：Nx=2000、Ng=1000、角度11×11、yz=20×20。',
            'Total共同500点MAE/RMSE=0.795364/0.970509 pp；原生2000点=0.799217/0.975147 pp。',
            '采用PCG同步修复后的验证通过结果；旧T、FLUKA S不变，不纳入原三方向的单因素稳定阶。','',
            '第14页补齐均匀角度11×11、21×21、41×41的全域/平台MAE、RMSE并列表，含Total、Primary Eq.108、Secondary Eq.109和Primary continuous。',
            '全域0<x≤40 cm；平台0<x<min(6 cm, FLUKA近端P50)，且参考剂量>10%。两者使用同一原生峰归一化，单位pp；数据见angle_fluka_errors.csv。','',
            '| 内容 | 页码 |','|---|---:|',f'| 综合摘要 | 4–{3+summary_n} |']
    for s in sections:
        readme.append(f'| {s["title"]} | {s["start_page"]}–{s["end_page"]} |')
    readme += ['', '完整专题来源/页码见sources_and_pages.csv；输入及输出SHA256见manifest.json。',
               'depth_energy_self_errors.csv另存所有分量的深度/能量曲线自差及有效阶。','',
               '注意：首轮cross_project_psi采用匹配实测T/sigma，angle_solver_bridge采用旧T，两批比较不能直接逐项相减。',
               'Water100完整模型no-angle 21网格按要求中止；局部IDD未收入。primary-only Water100的11/21运行完整并已收入。','',
               '复现：`verification/figure9/venv/bin/python verification/figure9/build_convergence_dossier.py`','']
    (OUT/'README.md').write_text('\n'.join(readme))
    print(json.dumps({'pdf':str(final),'pages':manifest['pages'],'source_pdfs':len(sources),'summary_pages':summary_n},ensure_ascii=False))


if __name__=='__main__':
    main()
