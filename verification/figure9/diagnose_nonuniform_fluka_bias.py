"""Quantify remaining IDD bias without modifying solver or fitting physics."""
import csv
import json
from pathlib import Path

import numpy as np

from analyze_water_dst import crossing, normalized
from run_low_energy_stopping_audit import ROOT, digest, write

OUT = ROOT/'water230_nonuniform_fluka_bias'


def stats(x, raw):
    y = normalized(raw)
    plateau = (x > .5)&(x < 6)
    return {'raw_peak': float(raw.max()), 'peak_depth_cm': float(x[raw.argmax()]),
            'signed_depth_integral': float(np.trapezoid(raw, x)),
            'plateau_mean_raw_0p5_6': float(raw[plateau].mean()),
            'FWHM_mm': float(10*(crossing(x, y, .5)-crossing(x, y, .5, distal=False))),
            'distal_W80_20_mm': float(10*(crossing(x, y, .2)-crossing(x, y, .8)))}


def main():
    OUT.mkdir(exist_ok=True)
    folder = ROOT/'water230_nonuniform_full_verified/n41_alpha3'
    assert json.loads((folder/'status.json').read_text())['complete']
    d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    x = d['depth_cm']
    refdir = ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous'
    p = np.loadtxt(refdir/'water_230_idd_primary_output.txt')
    s = np.loadtxt(refdir/'water_230_idd_secondary_difference.txt')
    # Reference raw DOSE is GeV/g, xy-integrated: multiply by 1000*rho.
    # Water rho=1. Original audit independently checked raw fort51/52 tables.
    refs = {'primary': (p[:, 0], 1000*p[:, 1]),
            'secondary_difference': (s[:, 0], 1000*s[:, 1]),
            'total': (s[:, 0], 1000*(s[:, 1]+np.interp(s[:, 0], p[:, 0], p[:, 1])))}
    components = {'primary': d['primary_continuous'],
                  'primary_material': d['primary_material'],
                  'primary_loss': d['primary_material']-d['primary_continuous'],
                  'primary_stopping': d['primary_stopping'],
                  'primary_T_residual': d['primary_continuous']-d['primary_stopping'],
                  'secondary_material': d['secondary_material'],
                  'total': d['primary_material']+d['secondary_material'],
                  'source_proxy': d['source_energy']}
    rows = []
    for name, raw in components.items():
        rows.append({'origin': 'nonuniform41', 'component': name,
                     **(stats(x, raw) if name in ('primary', 'total') else
                        {'raw_peak': float(raw.max()), 'peak_depth_cm': float(x[raw.argmax()]),
                         'signed_depth_integral': float(np.trapezoid(raw, x))})})
    for name, (fx, raw) in refs.items():
        r = stats(fx, raw) if name in ('primary', 'total') else {
            'raw_peak': float(raw.max()), 'peak_depth_cm': float(fx[raw.argmax()])}
        # Exact reference bin-average integral, not trapezoidal endpoints.
        r['signed_depth_integral'] = float(raw.sum()*.01)
        rows.append({'origin': 'FLUKA', 'component': name, **r})
    attribution = []
    old = np.genfromtxt(ROOT/'eq112_113_weak_reference_secondary/pcg_galerkin_bone_water230_moments/water230/pcg/angle21/fluka_S/dose_components_audit.csv', delimiter=',', names=True)
    for name in ('primary', 'total'):
        a = old['primary_continuous'] if name == 'primary' else old['primary_material']+old['secondary_material']
        b = components[name]
        pa, pb = max(a), max(b)
        # Exact ordered algebraic decomposition b/pb-a/pa:
        # first change raw state at pa, then change peak denominator.
        state = 100*(b-a)/pa
        denominator = 100*b*(1/pb-1/pa)
        change = 100*(b/pb-a/pa)
        np.testing.assert_allclose(state+denominator, change, atol=1e-12, rtol=0)
        mask = (x > 0)&(x < 6)
        fx, fr = refs[name]
        ref = np.interp(x, fx, normalized(fr))
        for depth in (1., 5., 20., 32.56):
            i = int(np.argmin(abs(x-depth)))
            attribution.append({'component': name, 'depth_cm': float(x[i]),
                                'raw_state_effect_pp': float(state[i]),
                                'peak_denominator_effect_pp': float(denominator[i]),
                                'sum_change_pp': float(change[i]),
                                'normalized_error_vs_FLUKA_pp': float(100*(b[i]/pb-ref[i]))})
    fields = ['origin', 'component', 'raw_peak', 'peak_depth_cm', 'signed_depth_integral',
              'plateau_mean_raw_0p5_6', 'FWHM_mm', 'distal_W80_20_mm']
    with (OUT/'absolute_shape_audit.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    with (OUT/'normalization_attribution.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(attribution[0])); w.writeheader(); w.writerows(attribution)
    lookup = {(r['origin'], r['component']): r for r in rows}
    summary = {'complete': True, 'absolute_and_shape': rows, 'normalization_attribution': attribution,
               'limits': ['Solver integrals are signed trapezoids from .02 to 40 cm; FLUKA integrals sum .01-cm bin averages.',
                          'Primary_T_residual is continuous minus stopping, not a species-independent straggling tally.',
                          'Source proxy is endpoint diagnostic, not the exact time-integrated secondary source.',
                          'FLUKA BEAMPART and remainder are not automatically identical to modeled populations.',
                          'Full nonuniform41 vs61 with lateral transport and secondary is not yet available.'],
               'dose_sha256': digest(folder/'dose_components_audit.csv')}
    write(OUT/'summary.json', summary)
    lines = ['# 非均匀角网格稳定后：FLUKA 偏差来源审查', '',
             '本报告仅分析已有数据，不修改物理输入、剂量公式或归一化方式。'
             '当前新完整结果为 Water230 非均匀41，primary-only 41/61 的峰稳定性不能替代完整模型41/61收敛证明。', '',
             '## 新完整结果的绝对量和峰宽', '',
             '| 分量/来源 | 原始峰值 MeV/cm | 深度积分 MeV | FWHM mm |', '|---|---:|---:|---:|']
    for origin in ('nonuniform41', 'FLUKA'):
        for name in ('primary', 'total'):
            r = lookup[origin, name]
            lines.append(f"| {name} / {origin} | {r['raw_peak']:.6f} | {r['signed_depth_integral']:.6f} | {r['FWHM_mm']:.6f} |")
    lines += ['', 'FLUKA原始DOSE乘1000*rho（水rho=1）转为MeV/cm。'
              '求解器积分为0.02–40 cm带符号梯形积分，FLUKA为4000个0.01 cm分箱平均值求和；'
              '它们用于差异诊断，不替代完整CN能量账。', '',
              '## 优先原因与证据', '',
              '1. **移除能量计分不等于局部沉积。** primary_material含完整灾变损失，'
              'total又加secondary_material。已有离散CN账本在均匀11下闭合到约1e-11 MeV，'
              '但material removal约250.723 MeV、source injection约23.000 MeV、'
              'net removal约227.723 MeV；FLUKA局部沉积约206.946 MeV。'
              '这说明求解器可准确解出一套与FLUKA剂量定义不同的量。不能直接把全部loss当局部沉积；'
              '也不能把扣source的诊断直接称为修复，历史扣source后归一化形状误差反而增大。', '',
              '2. **Primary 的能谱/射程展宽与损失模型。** Primary连续计分本身已有偏差，'
              '而secondary源项在当前解耦方程中不反向影响primary。应独立检查T(E)、'
              '入射谱与loss截面导致的生存率/谱形，不能只调整secondary。'
              '参考红线指南曾使用energy-dependent primary T scale，当前原始T与其输入不完全相同；'
              '这是输入版本线索，不是应直接套用的物理修复。', '',
              '3. **Secondary 定义和源谱不匹配。** FLUKA参考是total−BEAMPART，'
              '可能包含不同粒子及不同历史的沉积，不能等同于两群方程的secondary proton。'
              '当前源核行和守恒证明数值转移正确，不证明产额、能谱、角谱或核反冲/逃逸能量物理正确。', '',
              '4. **峰归一化放大了平台误差，但不是原始物理偏差的解释。** '
              'normalization_attribution.csv把均匀21→非均匀41的归一化变化精确拆成原始剂量变化与峰分母变化。'
              '即使入口原始剂量基本不变，峰上升也会让整个平台下降。需要同时检查绝对量与形状，不能靠换分母达标。', '',
              '## 次要或仍未排除的因素', '',
              '- PCG残差、角CN时间步、低能S体积分精度已有对照，影响远小于当前百分点偏差。'
              '同state/fine S的改善不等于一致推进修复；历史一致低能S修正仅改变归一化曲线约0.006 pp。',
              '- Emin=1 MeV的边界处置、负值尾部与FLUKA粒子截止仍需检查；cutoff已包含在stopping，不能重复加。',
              '- 当前41/61稳定结论来自关闭横向输运的primary-only实验；完整41/61、横向域/空间分辨率及secondary角谱仍需分别核查。', '',
              '## 最小可辨识试验顺序', '',
              '1. 固定非均匀角网格与所有计分，核对FLUKA BEAM的能量/动量宽度、角宽、单位及转换，'
              '并按同物种/历史标签构造可比较的绝对剂量；不从卡片负号直接推断sigma。',
              '2. Primary-only下逐项改变入射sigma_E与T(E)做灵敏度，保留原始峰/宽、平台、射程、生存率和能谱，'
              '分别报告状态变化与计分变化。用能谱或范围方差验证T，而非只拟合归一化IDD。',
              '3. 在新非均匀完整路径上加入CN逐阶段能量账，独立记录loss移除、secondary真实源注入、'
              '空间/角边界与cutoff，给局部沉积模型建立物种与核能量去向。',
              '4. 最后再测完整secondary/source与FLUKA相应物种计分，保持原始式(112)/(113)输出，'
              '任何新局部沉积定义另列；验证多个材料/能量后才判断1 pp目标。', '',
              '关联证据：../water230_depth_energy_order_angle11/discrete_energy_ledger/README.md、'
              '../water230_depth_energy_order_angle11/normalization_energy_audit/README.md、'
              '../fixed_score_investigation/README.md、../low_energy_stopping_water230_angle11/README.md。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
