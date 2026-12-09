"""Evidence and limits of probability-kernel repair and matched primary data."""
import csv
import json

import numpy as np

from build_consistent_angle_source import OUT
from run_low_energy_stopping_audit import ROOT,write,digest
from diagnose_nonuniform_fluka_bias import stats
from analyze_water_dst import normalized


def main():
    verification=json.loads((OUT/'angle_probability_verification.json').read_text())
    primary=json.loads((OUT/'primary_crossing_summary.json').read_text())
    tagged=json.loads((OUT/'tagged_primary_summary.json').read_text())
    matched=json.loads((OUT/'fluka_matched_dose/summary.json').read_text())
    assert all(d['complete'] for d in (verification,primary,tagged,matched))
    refdir=ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous'
    fp=np.loadtxt(refdir/'water_230_idd_primary_output.txt');fs=np.loadtxt(refdir/'water_230_idd_secondary_difference.txt')
    ref=fp[:,1]+fs[:,1]
    curves=[];metrics=[]
    folders=[('old41',ROOT/'three_bias_sources_checked/energy_ledger/coupled_no_transport_baseline')]
    folders += [(f'probability{n}',OUT/f'probability_n{n}') for n in (41,51,61)]
    for label,folder in folders:
        assert json.loads((folder/'status.json').read_text())['complete']
        d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        x=d['depth_cm'];p=d['primary_continuous'];s=d['secondary_material'];total=d['primary_material']+s
        err=100*(normalized(total)-np.interp(x,fp[:,0],normalized(ref)))
        metrics.append({'case':label,'primary_peak':float(p.max()),'secondary_peak':float(s.max()),
                        'secondary_peak_cm':float(x[s.argmax()]),'secondary_integral':float(np.trapezoid(s,x)),
                        'total_peak':float(total.max()),'total_full_mae_pp':float(abs(err).mean()),
                        'total_full_rmse_pp':float(np.sqrt(np.mean(err**2)))})
        if label in ('probability41','probability61'):
            n=int(label.removeprefix('probability'))
            baseline=np.genfromtxt(ROOT/f'water230_nonuniform_primary_verified/n{n}_alpha3/dose_components_audit.csv',delimiter=',',names=True)
            for key in ('primary_continuous','primary_stopping','primary_material'):
                np.testing.assert_allclose(d[key],baseline[key],atol=1e-10,rtol=0)
        curves.append((label,x,p,s,total))
    with (OUT/'source_control_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    # Same-run species raw-dose partition, consistently on the original full
    # coupled baseline nodes. This partitions a discrepancy, not a new dose.
    fresh=np.genfromtxt(OUT/'fluka_matched_dose/matched_dose_MeV_per_cm.csv',delimiter=',',names=True)
    full=np.genfromtxt(ROOT/'water230_nonuniform_full_verified/n41_alpha3/dose_components_audit.csv',delimiter=',',names=True)
    x=full['depth_cm'];interp=lambda k:np.interp(x,fresh['depth_cm'],fresh[k])
    primary_bias=full['primary_continuous']-interp('beam_primary')
    primary_loss=full['primary_material']-full['primary_continuous']
    secondary_bias=full['secondary_material']-interp('secondary_protons')
    missing_other=-interp('nonproton_remainder')
    rawbias=full['primary_material']+full['secondary_material']-interp('total')
    np.testing.assert_allclose(primary_bias+primary_loss+secondary_bias+missing_other,rawbias,atol=1e-13,rtol=0)
    attribution={k:float(np.trapezoid(v,x)) for k,v in (
        ('primary_continuous_bias',primary_bias),('primary_loss_score',primary_loss),
        ('transported_secondary_minus_secondary_proton_dose',secondary_bias),
        ('negative_nonproton_reference',missing_other),('total_bias',rawbias))}
    write(OUT/'matched_species_bias_partition.json',{'complete':True,'signed_integrals_MeV':attribution,
          'limits':'Full original coupled solver vs fresh matched FLUKA species tallies; signed .02-40cm node trapezoids, not exact CN ledger. Populations still require history correspondence. Nonproton reference is not added to solver as a fitted repair.'})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for label,x,p,s,total in curves:
        axes[0,0].plot(x,s,label=label);axes[0,1].plot(x,total,label=label)
    axes[0,0].set(xlim=(25,34),title='No transverse coupled source controls: secondary')
    axes[0,1].set(xlim=(30,34),title='Material total, primary physics unchanged')
    states=tagged['survival_control'];x=np.array([r['depth_cm'] for r in states])
    for key in ('FLUKA_survival','original_solver_survival','event_rate_solver_survival'):
        axes[1,0].plot(x,[r[key] for r in states],'o-',label=key)
    axes[1,0].set(title='Primary survival: independent event-rate control',ylabel='Per incident')
    for key in ('beam_primary','secondary_protons','nonproton_remainder'):
        axes[1,1].plot(fresh['depth_cm'],fresh[key],label=key)
    axes[1,1].set(title='Fresh same-run FLUKA dose channels',xlim=(0,40))
    for ax in axes.flat:ax.grid(alpha=.25);ax.legend(fontsize=7);ax.set_xlabel('Depth cm')
    fig.savefig(OUT/'phase1_results.pdf');fig.savefig(OUT/'phase1_results.png',dpi=160);plt.close(fig)
    peak=next(r for r in primary['rows'] if r['depth_cm']==32.56)
    tail6=next(r for r in tagged['tail_rows'] if r['depth_cm']==6.)
    tail20=next(r for r in tagged['tail_rows'] if r['depth_cm']==20.)
    lines=['# 第一阶段：统一secondary角概率及定位primary物理偏差','',
           '本轮均为Water230 PCG隔离实验。新增角核仅在设置BFPN_RADIAL_GAMMA_TABLE时启用；'
           '未覆盖正式模型、冻结输入或历史结果。81×81输运尝试被原PCG的4096角节点上限拒绝；本轮不扩展未经验证的GPU求解器，改为41/51/61输运，81及更细仅做独立角概率检查。完成独立CPU概率检查、41/51/61耦合无横向输运、'
           '三次20万历史FLUKA诊断（边界谱、核事件率、带事件标签的边界谱），以及一次20万历史同运行物种剂量计分。','',
           '## 已确认的primary误差来源','',
           f'- 32.56 cm：FLUKA primary正向穿越且E>=1 MeV的比例{peak["fluka_survival_Ege1"]:.6f} ± {peak["fluka_survival_se"]:.6f}；'
           f'PCG纵向J电流{peak["solver_J_mass"]:.6f}，比值{peak["survival_ratio_solver_over_fluka"]:.6f}。',
           f'- 同深度条件均能：FLUKA {peak["fluka_mean"]:.6f} MeV、PCG {peak["solver_mean"]:.6f} MeV；'
           f'条件能量方差：{peak["fluka_variance"]:.6f}/{peak["solver_signed_variance"]:.6f} MeV²。'
           '峰附近谱主体已接近，存活数量偏差比平均能量/方差偏差更显著。',
           f'- 同点原始剂量差按“先换数量、再换条件计分”精确拆分：数量项{peak["count_effect_MeV_cm"]:+.6f} MeV/cm，'
           f'条件能谱/计分项{peak["conditional_score_effect_MeV_cm"]:+.6f} MeV/cm。'
           '该代数归因不把不同运行的FLUKA统计量视为精确物理同一性，也没有用匹配数量重写生产IDD。',
           f'- 6 cm低能尾部（E<中位数−10 MeV）占存活者{100*tail6["fraction_tail"]:.4f}%，其中'
           f'{100*tail6["fraction_tail_with_prior_elastic"]:.4f}%经历过核弹性ICODE100；20 cm对应'
           f'{100*tail20["fraction_tail_with_prior_elastic"]:.4f}%。这是新运行的事件标签关联，非按曲线拟合推断。',
           f'- 6 cm无核弹性历史的FLUKA方差{tail6["no_elastic_variance"]:.6f} MeV²，PCG约1.753953；'
           '含核弹性者则有很宽的低能尾部。统一放大Gaussian T会把主体和远端一起展宽，不能替代这类离散能损。',
           '- 新标签谱在所有平面都没有prior_inelastic101>0的primary穿越，支持在本配置中把ICODE101作为beam-primary终止事件。'
           '这不是把所有核弹性事件也当移除的依据。','',
           '### 实测非弹性事件率控制','',
           '使用原未分层几何、200000历史独立测得ICODE101计数/primary轨迹长度。'
           '轨迹能量分箱采用现有split重建，同时保留endpoint分箱作系统对照；每20能群合并、至少100事件，'
           '只在可靠能区插值，其余保持原表；没有拟合IDD或引入幅值系数。',
           '- 225–235 MeV的独立细区间检查：sigma101≈0.009085 cm^-1，旧表轨迹加权≈0.003715 cm^-1。',
           '- 新控制6 cm存活0.946634，FLUKA0.946260；原控制0.966758。'
           '但20 cm仍为0.831870（FLUKA0.815745），32.56 cm为0.591401（FLUKA0.531155）。',
           f'- 新控制primary峰{tagged["event_candidate_metrics"]["raw_peak"]:.6f}，全区MAE/RMSE '
           f'{tagged["event_candidate_metrics"]["full_mae_pp"]:.6f}/{tagged["event_candidate_metrics"]["full_rmse_pp"]:.6f} pp；'
           '修正非弹性率只解释一部分数量偏差，未解决归一化形状。',
           '**物理修改方向：**实测非弹性移除 + 核弹性散射后的非局部能量/角度转移及提前rangeout。'
           '现有角扩散与Gaussian能量涨落不能自动表示罕见大能损。'
           '下一步必须从同一事件记录识别原入射质子的实际延续，不能用“最高能出射质子”代替身份标签。','',
           '### 对照口径与不确定度','',
           'FLUKA计分使用真正相同材料分层边界，读取ETRACK，不用DTRACK重建穿越能量；'
           'JTRACK=1、LTRACK=1、正向首次穿越、E>=1 MeV。每10000源历史一批，共20批估计标准误差。'
           '20万历史谱无重复正向穿越。PCG为已有primary-only无横向输运的带符号DG纵向J矩；'
           '在34 cm极小尾部存在负方差，保留原值，禁止据此作概率解释。'
           '同材料分层会影响自适应步长；与未分层相同统计量的系统复核尚未完成。'
           '完整模型primary峰与无横向控制相差约0.096%，不足以把当前约15%存活差简单归因于该空间控制。','',
           '## Secondary角核：同一测度、受控稀疏化，仍有有限网格误差','',
           '角核使用与拟合脚本一致的径向Gamma(theta)和均匀方位角，从入射方向旋转出射单位向量，'
           '推送概率到真实非均匀Q1节点。所有网格使用同一投影公式，不再切换到另一个密度采样分支。'
           '若论文P2原意是每单位立体角密度，则需重新核对参数语义；本实验明确采用拟合脚本的径向角分布定义。',
           '稀疏化同时限制累计丢失质量、二阶矩和四阶矩，各自<=1e-7；'
           '重新归一化后质量L1扰动<=2e-7/(1−1e-7)，二/四阶矩相对扰动<=1e-7/(1−1e-7)。'
           '域外与边界节点概率在条件归一化前单独记录，没有把它伪装成已正确计入的物理逃逸。',
           '独立Python向量化旋转/插值与C++实现交叉比较，覆盖5个能量、中心与偏轴入射、N=41/61/81/161/321/641。'
           '检查非负、概率、稀疏误差界以及多档径向/方位角求积。'
           '用于输运的64×128求积与128×256在所检41/81/321、50/200 MeV点的二/四阶矩差均<0.23%。',
           '**未宣称41/81角矩已精确。**正Q1节点投影会产生有限网格展宽。'
           '例如200 MeV中心行二阶矩相对目标误差41/61/81约53.1%/24.8%/14.1%，'
           '到641约0.23%；四阶矩到641约0.36%。150 MeV窄谱到641的二/四阶误差仍约0.48%/0.52%。'
           '因此本轮修复的是逼近同一概率模型和阈值一致性，不是用粗网格满足全部源矩精度。','',
           '### 新角核的2000步耦合控制','',
           'Nx2000、Ng500、sinh alpha3、无横向输运、primary+secondary，保持能谱、T/loss、计分不变。',
           '| 角核/网格 | Primary峰 | Secondary峰 | Secondary积分 MeV | Total全区MAE/RMSE pp |',
           '|---|---:|---:|---:|---:|']
    for r in metrics:
        lines.append(f'| {r["case"]} | {r["primary_peak"]:.6f} | {r["secondary_peak"]:.6f} | {r["secondary_integral"]:.6f} | {r["total_full_mae_pp"]:.6f}/{r["total_full_rmse_pp"]:.6f} |')
    lines += ['', '41/61新角核的primary三个分项与同网格原primary-only逐点差<1e-10。'
              '关闭新开关时串行/并行构建前10步与冻结耦合基线逐点差<1e-10。'
              '全部新运行PCG真实残差<1e-9，无显著breakdown/maxiter，所有输出有限。'
              '角网格输运曲线接近不能替代源角矩验证，也不能解释尚存的primary物理偏差。','',
              '## 同次FLUKA运行的剂量物种分解','',
              '原水材料、束流、8×8×40 cm几何，200000历史，独立随机种子；同次运行计分DOSE total、'
              'BEAMPART、PROTON。原始GeV/g分箱乘横向面积、1000和rho=1，得到MeV/cm；没有幅值拟合。'
              'secondary_protons=PROTON−BEAMPART，nonproton=total−PROTON。','',
              '| 分项 | 深度积分 MeV/入射粒子 | 峰 MeV/cm |', '|---|---:|---:|']
    for label,r in matched['profiles'].items():
        lines.append(f'| {label} | {r["integral_MeV"]:.6f} | {r["peak"]:.6f} |')
    lines += ['', '以上分解按代数逐点闭合；它不能证明两群求解器的物种/历史模型已经一致。'
              '差值的协方差误差未单独估计，不能用小差值与零的关系作过强推断。'
              'nonproton是实际剂量计分差，不是incoming−outgoing核事件残余，不得直接作为补偿曲线加进求解器。',
              '本轮保留原total公式，matched_species_bias_partition.json把原完整41结果的偏差分为continuous primary、'
              'primary灾变计分、transported secondary与真实secondary proton差、非质子遗漏。'
              '原CN账证实的内部转移重复计分问题仍待物理局部沉积模型修正。','',
              '## 本阶段结论与后续','',
              '1. 角核已有可运行的隔离实现和多网格证据；不再把概率行和守恒当作角谱正确性。'
              '当前粗网格对窄P2的角矩误差仍需用局部更细角表示或带亚格角矩的方案处理。',
              '2. Primary误差已定位到实测移除率偏低，以及核弹性造成的非Gaussian能损/提前rangeout候选。'
              '下一步建立带入射质子身份的弹性联合能角转移核，先验证存活曲线及能谱，再看IDD。',
              '3. Total已有同运行物种参考；下一步建立非质子沉积、内部转移、逃逸和核能量去向的计分账，'
              '保留原式输出作对照，不通过删项或归一化拟合达标。',
              '4. 本阶段没有完成完整横向输运的41/61/81测试，没有验证bone，也没有达到MAE/RMSE均<1 pp。','',
              '## 产物','',
              '- [本阶段图](phase1_results.pdf)、[Primary穿越谱](primary_crossing_comparison.pdf)。',
              '- source/为隔离源码；source.patch、source_manifest.json、各binary与输入manifest可追踪。',
              '- angle_probability_grid_checks.csv、angle_probability_verification.json、source_control_metrics.csv。',
              '- primary_crossing_comparison.csv、tagged_primary_tail.csv、primary_event_sigma/event_rate_bins.csv。',
              '- fluka_matched_dose/matched_dose_MeV_per_cm.csv、summary.json、原始fort和lis。',
              '- fluka_removal/为首轮未激活USDRAW、核计数为零的失败诊断，已标invalid、排除；'
              '有效事件率来自fluka_removal_usdraw/，入口卡WHAT(4)=1。','']
    (OUT/'README.md').write_text('\n'.join(lines))
    write(OUT/'phase1_summary.json',{'complete':True,'source_metrics':metrics,'primary_peak_state':peak,
          'tagged':tagged,'matched_species':matched,'attribution':attribution,
          'limits':'Water230 isolated opt-in experimental kernel. Full-depth coupled controls omit transverse transport; no production promotion, bone check, full spatial convergence or sub-1pp claim.'})
    print(json.dumps({'source_metrics':metrics,'matched':matched['profiles'],'bias_partition':attribution},indent=2))


if __name__=='__main__':main()
