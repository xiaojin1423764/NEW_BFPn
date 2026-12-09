"""Summarize original-equation-only followup without promoting coefficients."""
import json
from audit_original_equation_inputs import OUT

def main():
    s=json.loads((OUT/'summary.json').read_text());m=s['metrics'];get=lambda n:next(r for r in m if r['case']==n)
    b=get('pooled_g20_min11');c=get('pooled_g20_min11_angle61');fine=get('pooled_g20_min11_nx4000')
    lines=['# 保持原方程：sigma_c,t、角网格、能谱及计分核查','',
      '本轮未增加任何物理项。全部输运使用原 water230_nonuniform_primary_verified 求解器（不包含elastic_jump补丁），primary-only、关闭横向输运、FLUKA S、原T/角扩散；仅替换原有sigma_c,t输入。环境清除全部历史BFPN开关后只启用非均匀网格与诊断输出。',
      '', '## 本轮新增实际运行','',
      '合并两次独立FLUKA运行，共40万历史。以ICODE101事件数/原primary路径长度计算sigma；每箱至少200事件，仅在可靠箱中心之间插值，外侧保留原表。用5.18、10.36、20.72MeV箱宽及不同低能覆盖范围作对照，无IDD幅值拟合。pooled_g20_min11实际可靠中心范围16.54–234.10MeV，不能理解为11MeV以下也被替换。',
      '', '| 配置 | Peak MeV/cm | MAE pp | RMSE pp | J mass at32.56cm |', '|---|---:|---:|---:|---:|']
    for r in m:lines.append(f"| {r['case']} | {r['raw_peak']:.6f} | {r['full_mae_pp']:.6f} | {r['full_rmse_pp']:.6f} | {r['survival_32_56cm']:.6f} |")
    lines+=['', 'MAE/RMSE采用各曲线独立峰值归一化，参考在自身网格归一化后插值，比较0–40cm。metrics.csv也给出独立新种子FLUKA参考结果。所有新运行剂量有限，PCG真实残差<1e-9且无显著breakdown/maxiter。',
      '', f"相同pooled_g20_min11输入，41→61角网格峰值变化{100*(c['raw_peak']/b['raw_peak']-1):.5f}%；MAE {b['full_mae_pp']:.6f}→{c['full_mae_pp']:.6f}，RMSE {b['full_rmse_pp']:.6f}→{c['full_rmse_pp']:.6f}。深度步长0.02→0.01cm的MAE/RMSE变为{fine['full_mae_pp']:.6f}/{fine['full_rmse_pp']:.6f}。未解决相对FLUKA误差随加密递减或双双<1pp的问题。",
      '', '## 输入与单位核对','',
      '- sigma表500行直接对应500个能群中心，未触发重采样；实测输出能量中心与1+(g+0.5)*259/500一致。输入率单位1/cm；能量推进乘sqrt(q)，没有再乘rho。当前water密度1，不能由此推断bone单位已验证。',
      '- 路径长度按每段连续能损跨能群分配，既有两次运行总分配路径/endpoint总路径相对差均约1.4e-6；总路径核对不证明能损沿轨迹线性分配逐箱精确，新的箱宽/独立种子对照用于评估这一不确定性。',
      '- 原先实测表仅从约37MeV起替换；本轮扩到16.54MeV中心。低能覆盖遗漏确实存在，但补足后未改善峰和归一化误差，不能视为主要修复点。',
      '- FLUKA原primary穿越样本中没有prior ICODE101；与本次把101当移除一致。ICODE100后仍存在primary穿越，不能把全部核弹性事件直接加进sigma当死亡。',
      '', '## S、T与角矩：分历史标签再比较','',
      '6cm独立FLUKA标签样本：',
      '', '| 样本 | Mean energy MeV | Variance MeV² | mean(tan²theta) |', '|---|---:|---:|---:|']
    tags=[r for r in s['tagged'] if r['depth_cm']==6]
    for r in tags:lines.append(f"| FLUKA {r['tag']} | {r['mean_MeV']:.6f} | {r['variance_MeV2']:.6f} | {r['mean_r2']:.8f} |")
    t=tags[0];lines.append(f"| PCG sigma-only | {t['solver_sigma_only_signed_mean']:.6f} | {t['solver_sigma_only_signed_variance']:.6f} | {t['solver_sigma_only_mean_r2']:.8f} |")
    lines+=['', 'PCG能量均值接近未经历核弹性的FLUKA群体，但该群体的角二阶矩约为PCG一半；完整FLUKA角矩又显著高于PCG。说明不能把完整角矩差直接解释成库仑角扩散系数过小。no_prior_elastic是条件样本，仍有选择效应，不是严格测得纯库仑传播系数；未据此乘0.5或其他倍数。',
      '', '同样，完整能谱方差含少量非Gaussian低能尾。6cm只有约3.2% primary经历核弹性，却显著提高总体方差；单纯放大电子能量涨落T会同时改变主峰宽度，不能因总体方差大就直接调整T。此处只是诊断，不要求新增物理项。',
      '', '## 剂量计分核对','',
      f"在新pooled_g20_min11状态上只换restricted计分（推进S不变），峰为{s['restricted_score']['raw_peak']:.6f}MeV/cm，MAE/RMSE={s['restricted_score']['full_mae_pp']:.6f}/{s['restricted_score']['full_rmse_pp']:.6f}pp。未修复峰值偏高；该重计分没有显式电子输运，不能宣称严格等价BEAMPART。",
      '', '## 判断','',
      '已允许的sigma替换能降低绝对峰和早期存活偏差，但分箱、独立采样、低能覆盖与41/61角网格检查均未找到把现有模型推到FLUKA的修复。S电子stopping已匹配输入；均值/核心谱较接近无核弹性群体，而完整历史定义不同。原方程系数是否能在保持物理含义下充分描述目标仍未证实，不能承诺只调sigma就实现1%。',
      '', '下一步若继续限制原方程，应直接测量无核弹性条件下的局部连续能损和方向增量，核对S/T/库仑角扩散的局部矩，而不是拟合完整IDD或直接用条件终点方差反推系数；同时保留原始总剂量的内部能量重复计分问题作为独立检查。',
      '', '产物：[对照图](original_equation_controls.pdf)、metrics.csv、tagged_conditional_comparison.csv、各运行manifest与status。复现：audit_original_equation_inputs.py → analyze_original_equation_inputs.py → report_original_equation_inputs.py。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
