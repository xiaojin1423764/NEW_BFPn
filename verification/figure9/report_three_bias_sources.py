"""Summarize completed diagnostics without changing baseline model outputs."""
import csv
import json
from pathlib import Path

import numpy as np

from run_low_energy_stopping_audit import ROOT, digest, write
from analyze_water_dst import normalized

OUT = ROOT/'three_bias_sources_checked'


def main():
    primary = json.loads((OUT/'primary_summary.json').read_text())
    energy = json.loads((OUT/'energy_ledger/summary.json').read_text())
    secondary = json.loads((OUT/'secondary/summary.json').read_text())
    restricted = json.loads((OUT/'restricted_score/summary.json').read_text())
    center = json.loads((OUT/'secondary/production_center_validation.json').read_text())
    assert all(d['complete'] for d in (primary, energy, secondary, restricted, center))
    # Fixed-width card, independently reproduce original generator conversion.
    card_path = Path('/home/xiaojin/projects/github/BFPn_GPU/fluka_inputs/paper_homogeneous/water_230/paper_water_230.inp')
    card = next(s for s in card_path.read_text().splitlines() if s.startswith('BEAM '))
    fields = [float(card[10+10*i:20+10*i]) for i in range(6)]
    E, mp = -1000*fields[0], 938.2720813
    p = np.sqrt(E*(E+2*mp)); fwhm = 2*np.sqrt(2*np.log(2))
    sigp = abs(fields[1])*1000/fwhm
    z, w = np.polynomial.hermite.hermgauss(80)
    kinetic = np.sqrt((p+np.sqrt(2)*sigp*z)**2+mp**2)-mp
    mean = float(w@kinetic/np.sqrt(np.pi))
    sigma = float(np.sqrt(w@((kinetic-mean)**2)/np.sqrt(np.pi)))
    beam = {'card': card, 'card_sha256': digest(card_path), 'sigma_E_linear_MeV': float(sigp*p/(E+mp)),
            'sigma_E_exact_MeV': sigma, 'mean_E_exact_MeV': mean,
            'sigma_angle_rad': float(abs(fields[2])/1000/fwhm),
            'sigma_spot_cm': float(abs(fields[3])/fwhm),
            'reference_delta_threshold_MeV': .3}
    write(OUT/'beam_audit.json', beam)
    full = ROOT/'water230_nonuniform_full_verified/n41_alpha3'
    d = np.genfromtxt(full/'dose_components_audit.csv', delimiter=',', names=True)
    x = d['depth_cm']; refdir = ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous'
    p = np.loadtxt(refdir/'water_230_idd_primary_output.txt')
    s = np.loadtxt(refdir/'water_230_idd_secondary_difference.txt')
    fp = np.interp(x, p[:, 0], 1000*p[:, 1])
    fs = np.interp(x, s[:, 0], 1000*s[:, 1])
    loss = d['primary_material']-d['primary_continuous']
    components = {'primary_bias': d['primary_continuous']-fp,
                  'primary_catastrophic_score': loss,
                  'transported_secondary_minus_reference_remainder': d['secondary_material']-fs}
    total_residual = d['primary_material']+d['secondary_material']-fp-fs
    np.testing.assert_allclose(sum(components.values()), total_residual, atol=1e-13, rtol=0)
    remainder = loss+d['secondary_material']
    decomposition = {k: float(np.trapezoid(v, x)) for k, v in components.items()}
    decomposition.update(total_bias=float(np.trapezoid(total_residual, x)),
                         model_total_minus_continuous_integral=float(np.trapezoid(remainder, x)),
                         reference_total_minus_primary_integral_same_nodes=float(np.trapezoid(fs, x)))
    write(OUT/'full_raw_bias_decomposition.json', decomposition)
    scores = {'original_material': d['primary_material']+d['secondary_material'],
              'minus_source_PROXY': d['primary_material']+d['secondary_material']-d['source_energy'],
              'continuous_primary_plus_secondary': d['primary_continuous']+d['secondary_material']}
    metrics = []
    reference_total_peak = float(np.max(1000*(p[:, 1]+np.interp(p[:, 0], s[:, 0], s[:, 1]))))
    for name, y in scores.items():
        err = 100*(normalized(y)-(fp+fs)/reference_total_peak)
        metrics.append({'diagnostic_score': name, 'peak': float(y.max()),
                        'signed_integral': float(np.trapezoid(y, x)),
                        'full_mae_pp': float(abs(err).mean()),
                        'full_rmse_pp': float(np.sqrt(np.mean(err**2)))})
    with (OUT/'full_score_definitions_DIAGNOSTIC.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0])); writer.writeheader(); writer.writerows(metrics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    axes[0, 0].plot(x, fp+fs, 'k--', label='FLUKA total')
    for k, y in scores.items(): axes[0, 0].plot(x, y, label=k)
    axes[0, 0].set(title='Full coupled 41: score definitions', ylabel='MeV/cm')
    for k, y in components.items(): axes[0, 1].plot(x, y, label=k)
    axes[0, 1].set(title='Exact decomposition of raw total bias', ylabel='MeV/cm')
    grids = np.genfromtxt(OUT/'secondary/angular_center_grid_audit.csv', delimiter=',', names=True, dtype=None, encoding='utf8')
    for E in np.unique(grids['E_MeV']):
        a = grids[grids['E_MeV']==E]
        axes[1, 0].plot(a['n'], a['production_m2_deg2']/a['target_m2_deg2'], 'o-', label=f'{E:.0f} MeV')
    axes[1, 0].axhline(1, color='k', ls='--')
    axes[1, 0].set(xscale='log', yscale='log', title='Central source row: angular second moment / target', xlabel='N per angle axis')
    for label in ('baseline', 'P1_loss_mean_x10', 'P2_scale_x3'):
        folder = OUT/'energy_ledger/coupled_no_transport_baseline' if label=='baseline' else OUT/'secondary'/label
        a = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        axes[1, 1].plot(a['depth_cm'], a['secondary_material'], label=label)
    axes[1, 1].plot(x, fs, 'k--', label='FLUKA total-BEAMPART (different population)')
    axes[1, 1].set(title='No-transverse coupled source sensitivity', ylabel='MeV/cm')
    for ax in axes.flat:
        ax.grid(alpha=.25); ax.legend(fontsize=7)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 1]): ax.set(xlim=(0, 40), xlabel='Depth cm')
    fig.savefig(OUT/'three_sources_checks.pdf'); fig.savefig(OUT/'three_sources_checks.png', dpi=160); plt.close(fig)
    ledger = energy['ledger']
    lines = ['# 三项偏差来源检查：Water230 非均匀 PCG', '',
             '本轮完成六组primary单因素控制、两组secondary源核控制、非均匀耦合CN逐阶段能量账、'
             '真实FLUKA restricted GETLET导出与同状态重计分、实际源核CSC验证及角核网格审查。'
             '所有物理控制仅用于诊断，没有写回正式输入、修改现有基线或通过拟合宣布1%达标。', '',
             '## 1. Primary：束流宽度一致，但展宽和存活率需分开处理', '',
             f'FLUKA原BEAM卡按动量FWHM转换，线性能量sigma={beam["sigma_E_linear_MeV"]:.9f} MeV；'
             f'对Gaussian动量做80点Gauss-Hermite非线性转换，sigma={sigma:.9f} MeV，均值={mean:.9f} MeV。'
             f'角sigma={beam["sigma_angle_rad"]:.9g} rad，横向sigma={beam["sigma_spot_cm"]:.9g} cm。'
             '与当前求解器输入一致；没有发现能宽单位错误。', '',
             '以下固定sinh41 alpha3、Nx2000、Ng500、FLUKA S，primary-only、关闭横向输运。'
             '参考FLUKA primary峰16.718720 MeV/cm，FWHM29.127672 mm，远端W80-20=5.521542 mm，积分184.465347 MeV。', '',
             '| 单因素 | 峰 MeV/cm | FWHM mm | W80–20 mm | 积分 MeV | 全区MAE/RMSE pp |',
             '|---|---:|---:|---:|---:|---:|']
    for r in primary['metrics']:
        lines.append(f'| {r["case"]} | {r["raw_peak"]:.6f} | {r["FWHM_mm"]:.6f} | {r["distal_W80_20_mm"]:.6f} | {r["signed_depth_integral"]:.6f} | {r["full_mae_pp"]:.6f}/{r["full_rmse_pp"]:.6f} |')
    lines += ['', '**判断：**能宽/T控制峰形，loss控制存活率和能量积分。'
              'sigmaE=1.5或T×1.5虽改善MAE，但把原本较接近参考的远端W80–20拓宽至6.49/6.16 mm。'
              'loss×1.2降峰并减少积分，峰宽几乎不变。因此不能从MAE改善推断单一参数物理正确，'
              '更不能把输入束流改成1.5 MeV当作修复。连续能量Gaussian近似、T(E)能量依赖、'
              '灾变截面/BEAMPART存活定义仍是候选，需要同历史标签能谱或事件方差验证。', '',
              '### Restricted stopping计分核对', '',
              '原FLUKA .out明确写明delta-ray生产阈值0.3 MeV，而当前S表为unrestricted GETLET。'
              '本轮实际调用同版本GETLET，阈值3e-4 GeV；230 MeV的restricted/unrestricted S为'
              f'{restricted["stopping_at_230_MeV"]["restricted"]:.9f}/{restricted["stopping_at_230_MeV"]["unrestricted"]:.9f} MeV/cm。'
              '只改变同一primary状态的计分，保持推进S/T/loss完全不变：', '',
              '| 同状态计分 | 峰 | 积分 MeV | 入口平台均值 | 全区RMSE pp |', '|---|---:|---:|---:|---:|']
    for r in restricted['metrics']:
        lines.append(f'| {r["score"]} | {r["raw_peak"]:.6f} | {r["signed_depth_integral"]:.6f} | {r["plateau_mean_raw_0p5_6"]:.6f} | {r["full_rmse_pp"]:.6f} |')
    lines += ['', 'Restricted计分减少约1.453 MeV，入口平台由4.20244降至4.10037，接近FLUKA4.08431；'
              '但峰保持19.12708，归一化RMSE反而增大。可解释一部分绝对平台偏差，解释不了primary峰。'
              '这只是BEAMPART计分候选核对，未显式追踪电子，不能宣称完全同口径。', '',
              '## 2. Total：明确证实移除计分包含再次注入的能量', '',
              '在验证过的非均匀耦合代码上仅插入只读诊断。Ny=Nz=14完整空间网格前10步，'
              '有/无诊断所有剂量分项逐点完全相同；另在Ny=Nz=1关闭横向输运运行2000步，'
              '有/无诊断分项逐点完全相同。以下为后者的真实CN算子端点/源数组时间积分，非dose曲线梯形近似：', '',
              '| 能量账项 | MeV/入射粒子 |', '|---|---:|']
    for label, key in [('入射能量','initial_energy'),('材料移除计分','material_removal'),('其中stopping','stopping'),
                       ('其中catastrophic移除','catastrophic_removal'),('其中T计分残余','T_residual'),
                       ('真实secondary源注入','source_injection'),('材料移除减源注入','net_energy_removal'),('角边界阶段变化','angle_change')]:
        lines.append(f'| {label} | {ledger[key]:.9f} |')
    lines += ['', f'全局账本残差{ledger["global_closure_residual"]:.3g} MeV，最大单次CN残差{ledger["max_cn_residual"]:.3g} MeV。'
              '关系为material removal ≈ initial energy + internal source injection + stage changes。'
              '当前material total因此包含内部转移后再次移除的能量，不能直接认定为局部沉积剂量。'
              'cutoff=0.864519 MeV已经包含在stopping中，禁止重复加。', '',
              '减source能消除这项模型内部重复，但净移除约230 MeV仍不等于FLUKA206.946 MeV的局部剂量：'
              '关闭横向输运的控制没有横向逃逸，且核反应、非质子物种和未跟踪能量去向不完整。'
              '这里不是完整14×14非均匀2000步能量账；完整路径仅验证前10步，不能用此账宣称全模型所有边界已闭合。', '',
              '### 完整41结果的严格分项口径', '',
              '完整计算主结果为primary_continuous，而total仍为primary_material+secondary_material。'
              '因此对应FLUKA total−BEAMPART的模型差值必须包含primary_loss，不能只比较transported secondary。', '',
              f'- 模型total−primary_continuous积分：{decomposition["model_total_minus_continuous_integral"]:.6f} MeV；FLUKA差值精确分箱积分22.480708 MeV。',
              '- 其中模型primary_loss约35.235785 MeV，transported secondary约23.018780 MeV。',
              '- 先前“secondary积分接近参考”仅是23.02与22.48的数值接近；这两个量的粒子/计分口径不同，不能据此认为secondary总量已正确。', '',
              '同状态扣source或去loss的曲线仅列作诊断，指标见full_score_definitions_DIAGNOSTIC.csv；'
              '没有把它们当作物理修复或覆盖原式(112)/(113)。', '',
              '## 3. Secondary：能量源核把大量粒子送到接近入射的能量', '',
              '实际weak_source_energy_audit中：200.171 MeV父粒子的输出均能196.899 MeV；'
              '230.215 MeV父粒子的输出均能230.020 MeV。该高能近存活分量容易在原primary Bragg区继续沉积。'
              '实际表生成命令/原事件样本未随当前表保留，不能从文件名判断它是否包含leading proton。'
              '需要用同一事件集重建移除率、全部/非leading产额、联合能角核与BEAMPART历史规则。', '',
              '以下在与能量账相同的关闭横向输运控制中，只改P1或P2；率表不变，primary三个分项逐点完全相同。'
              '倍率刻意用于区分机制，没有声称是物理取值。', '',
              '| 源项控制 | Secondary峰 | 峰深 cm | Secondary积分 MeV |', '|---|---:|---:|---:|']
    for r in secondary['metrics']:
        lines.append(f'| {r["case"]} | {r["secondary_peak"]:.6f} | {r["secondary_peak_depth_cm"]:.3f} | {r["secondary_integral"]:.6f} |')
    lines += ['', 'P1平均损失×10使峰从32.18移至29.94 cm并下降约57%；P2角尺度×3只使峰降低约0.7%。'
              '在此关闭横向输运控制中，能量核比这次角尺度控制更能解释secondary在Bragg区过度堆积。'
              '不能由此断言完整横向输运中角谱不重要，因为角谱也影响侧向逃逸。', '',
              '### 新定位的P2角离散一致性问题', '',
              '1. subcell分支强制角二阶矩为k(k+1)b²；resolved分支按theta^(k−1) exp(−theta/b)乘投影单元面积采样。'
              '对中心入射方向，投影面积的径向测度为tan(theta)sec²(theta)dtheta；两分支不是同一个角分布。'
              '以200.171 MeV为例，目标0.418191 deg²，41中心行保持该值，61中心行实际公式给出0.760913 deg²。'
              '这使加密跨越分支时改变源项角谱。',
              '2. resolved分支把归一化后单项概率<1e-3置零，再重新归一化。固定的单项阈值没有网格无关的累计质量/矩误差界。'
              '例如200 MeV中心行，N=401阈值前后保留质量约0.695，N=801所有项低于阈值，会退化为最大权重点的单方向源。'
              '行和仍然等于1，因此之前的源核概率守恒检查发现不了此问题。',
              '3. 当前41中心行预测已与生产代码实际保存的CSC指针/索引/权重逐项还原结果核对，六个能量点误差<1e-10。'
              '61以上是独立重建源核中心行的诊断，不是完整输运运行。精确数据见angular_center_grid_audit.csv和production_center_validation.json。', '',
              '**这项问题影响secondary，不影响已解耦primary的峰；它不能解释全部FLUKA偏差，但属于必须修正的角收敛障碍。**', '',
              '### 历史物种数据的可用性', '',
              '参考仓库存在physical_species_genealogy_inventory.csv和physical_closure_summary.md，记录中子、光子、重核、逃逸及未分配核能量。'
              '但原事件CSV和独立物种计分原始文件目前未完整保留。历史figure9_fluka_channel_closed_reference.csv的构建含幅值拟合、'
              '出现负的物种分量与非零closure residual，不能作为本轮无拟合、同口径的物种参考。'
              '因此核能量分配和BEAMPART对应尚未被数据彻底解决，不会把event residual直接当局部剂量。', '',
              '## 后续修复顺序', '',
              '1. 先统一P2两分支的概率测度，改用有累计质量及角矩误差界的稀疏化；独立检查质量、二/四阶矩及多档网格。',
              '2. 同时保留原式(112)/(113)，另建立局部沉积账，明确secondary内部转移、非质子能量和逃逸，不通过删项拟合总曲线。',
              '3. 用同束流、同事件/历史定义核对primary能谱与primary存活，检验T(E)及非Gaussian能损近似；重建secondary联合能角源。',
              '4. 在Water230通过后做bone与其他能量的独立验证，最后检查MAE和RMSE是否都<1 pp。'
              '本轮没有把Water结果外推为bone已验证，也没有完成完整41/61输运收敛测试。', '',
              '## 产物与复现', '',
              '- [诊断总图](three_sources_checks.pdf)、[Primary单因素图](primary_sensitivity.pdf)。',
              '- primary_sensitivity.csv、beam_audit.json、restricted_score/summary.json。',
              '- energy_ledger/summary.json、完整CN/阶段csv与只读source.patch。',
              '- secondary/source_law_audit.csv、angular_center_grid_audit.csv、production_center_validation.json、summary.json。',
              '- full_raw_bias_decomposition.json、full_score_definitions_DIAGNOSTIC.csv、各运行日志/manifest/状态及PCG真实残差。', '',
              '```bash',
              'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/check_three_bias_sources.py',
              'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/check_nonuniform_energy_ledger.py',
              'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/check_secondary_bias.py',
              'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/check_restricted_primary_score.py',
              'OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/report_three_bias_sources.py',
              '```']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    write(OUT/'summary.json', {'complete': True, 'beam': beam, 'primary': primary, 'energy': energy,
          'secondary': secondary, 'restricted': restricted, 'decomposition': decomposition,
          'limits': 'All full-depth newly run controls omit transverse transport. Full-grid read-only regression only ten steps. No physical correction promoted; no bone validation or sub-1pp claim.'})
    print(json.dumps({'beam': beam, 'decomposition': decomposition, 'diagnostic_score_metrics': metrics}, indent=2))


if __name__ == '__main__':
    main()
