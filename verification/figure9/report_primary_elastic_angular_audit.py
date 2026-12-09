"""Write the source/angle-correlation audit and finer-depth control conclusions."""
import json
from run_primary_elastic_controls import OUT

def main():
    folder=OUT/'angular_audit';s=json.loads((folder/'summary.json').read_text());full=json.loads((OUT/'summary.json').read_text())
    lines=['# Primary 核弹性角度—能量关联核查','',
      '结论：现有primary角扩散没有显式核弹性角度转移，而FLUKA中核弹性偏转与能量损失强相关。剩余偏差支持继续检查联合转移，尚不能证明它能解释全部约4%的primary存活率差。',
      '', '## 源码与物理来源','',
      '- `source/src/bfpm_solver.cu:3441` 的computeTransportCrossSection仅按元素混合屏蔽Rutherford动量转移截面，角算子乘rho*sigma_tr/2。它不读取ICODE100核弹性事件、核弹性微分截面或新能量跳跃表。',
      '- `straggling_at_energy`是电子碰撞能量涨落公式；primary停止本实验使用FLUKA电子stopping表。`data_cross.txt`控制secondary源的P2参数，不是primary角扩散系数。',
      '- 已安装FLUKA4-5.2手册2.1.2说明独立核弹性模型与氢反冲输运；2.1.4说明多重库仑散射。源码没有发现核弹性项被显式重复计入，但仅凭这项核查不能排除有效模型中的库仑大角尾/核库仑干涉重叠。',
      '', '## 事件关联','',
      '| 入射能量 MeV | 事件数 | corr(损失,偏转角) | 核弹性输运率/库仑输运率 |', '|---|---:|---:|---:|']
    for r in s['rows']:
        if (21<r['Elo']<22) or (104<r['Elo']<105) or (218<r['Elo']<219):
            lines.append(f"| {r['Elo']:.2f}–{r['Ehi']:.2f} | {r['events']} | {r['corr_loss_theta']:.4f} | {r['nuclear_transport_over_coulomb']:.3f} |")
    lines+=['', '输运率按lambda*mean(1-cos(theta))与rho*sigma_tr比较，只是角一阶谐波的尺度诊断；不能据此把核弹性替换成扩散系数，也不能给整个角扩散乘经验倍数。',
      '', '## 实际穿越角矩','',
      '| 深度 cm | PCG能量跳跃后 mean(tan²theta) | FLUKA全前向 | FLUKA仅≤45°的未归一化贡献 |', '|---|---:|---:|---:|']
    for r in s['crossing_moments']:
        if r['case']=='event_sigma_jump64' and r['depth_cm'] in (6.,20.,32.56):
            lines.append(f"| {r['depth_cm']:.2f} | {r['solver_mean_r2']:.7f} | {r['FLUKA_full_mean_r2']:.7f} | {r['FLUKA_r2_core45_contribution']:.7f} |")
    lines+=['', '即使只计入FLUKA≤45°的角矩贡献，差距仍存在。PCG角域是u,v∈[-1,1]的有限正方形，FLUKA是完整前向支撑；两者条件样本不同，不能当成严格同域误差。',
      '', '现有核弹性事件表显示低能存在大角/后向延续。对轴向入射并均匀方位角，11.36–21.72MeV约17.16%事件出角域，21.72–32.08MeV约6.91%。这是角域截断诊断，不能将这些原primary简单判成物理死亡，也不能把剩余概率强制归一化来掩盖损失。',
      '', '## 深度步长补查','', '| dx cm | MAE pp | RMSE pp | Peak MeV/cm |', '|---|---:|---:|---:|']
    for name,dt in [('event_sigma_jump64',.02),('event_sigma_jump64_dt_half',.01),('event_sigma_jump64_dt_quarter',.005)]:
        r=next(r for r in full['metrics'] if r['case']==name)
        lines.append(f"| {dt} | {r['full_mae_pp']:.6f} | {r['full_rmse_pp']:.6f} | {r['peak_MeV_cm']:.6f} |")
    lines+=['', '这里MAE/RMSE都是各曲线独立峰值归一化后，在0–40cm的百分点误差。进一步加密没有稳定双双<1pp；不能把0.02cm那一次当作已达标。',
      '', '## 下一步实现约束','',
      '1. 保留同一次核弹性事件的(outgoing/incoming能量比,偏转角)配对，绕入射方向旋转并积分方位角，避免独立抽样破坏相关性。',
      '2. 用精确P1能量映射和正Q1角概率投影，按J电流测度转换源密度；按入射路径因子计事件率。增加质量、能量转移和角域外通量的独立账本。',
      '3. 先做单事件/固定能量CPU对照及角度、能量矩收敛验证。大角、后向与角域边界应显式记账；有限域外逃不是非弹性死亡，不能用它凑存活率。',
      '4. 联合核验证后再做PCG完整对照，并检查角域大小与能量/深度网格稳定性，再扩展到secondary和bone总剂量。',
      '', '本轮没有修改生产求解器或加入未经验证的核弹性角扩散倍数；记录是诊断证据，不是最终联合输运模型。',
      '', '产物：angular_audit.pdf、event_angle_energy.csv、crossing_angle_moments.csv、summary.json。复现：运行audit_primary_elastic_angles.py与report_primary_elastic_angular_audit.py。']
    (folder/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
