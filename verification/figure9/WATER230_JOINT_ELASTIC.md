# Water230：初级移除率与核弹性能量–方向联合输运

目的：区分初级核非弹性移除率、核弹性输运和角度离散对 Bragg 峰偏高的影响。所有比较使用 40 cm 水柱、深度步长 0.02 cm、500 能群和原横截面；只在专用验证构建中修改初级输运。FLUKA 的 IDD 只作独立评分，不参与参数估计或归一化校准。

## 1. 原方程里的初级移除率

论文 `2504.00340v1.pdf` 的式 (1) 将灾难性散射写成源项减去 \(\sigma_{c,t}\psi\)；式 (10a) 对初级质子保留 \(-\sigma_{c,t}\psi_p\)，初级在此失去身份。一次核反应可以产生多个粒子，初级终止率与出射次级源的计数对象不同。此阶段只重估初级移除率，不对次级的核反应率或出生源作相同替换。

以 FLUKA 的初级核非弹性 ICODE 101 记录作为这个初级损失项的测量代理。对于入射能量箱 \(B\)，合并两次独立统计：

\[
\widehat{\sigma}_{101}(B)=\frac{N_{101,1}(B)+N_{101,2}(B)}{L_1(B)+L_2(B)},
\quad L_j(B)=\text{样本 }j\text{ 中初级质子在 }B\text{ 内走过的实际总路程（cm）}.
\]

10.36 MeV 统计箱的可用中心为 16.54–234.10 MeV，500 能群按中心线性插值，范围外保留旧值。初级入射群 230.215 MeV 的值从 0.00325418 变为 0.00926562 cm⁻¹。接入投影方程时对实际路程率应用一次 \(ds/dx=1/\mu=\sqrt{1+u^2+v^2}\)。ICODE 100 核弹性事件可继续追踪同一初级，不并入非弹性终止；横向越过材料边界、出投影角域和回散也不并入 101。

旧 PCG 材料剂量公式将移除的初级能量计入本地沉积。裸替换移除率会直接放大这个计分项，不能用入口上翘来判定事件率失真。和 FLUKA 初级 BEAMPART 对照时使用初级连续计分（严格式的 \(S,T\) 项，`--primary-dose-exclude-loss`）；`idd_angle_102a_output.txt` 是独立角能量矩。初级连续计分是可比代理，局部电子能量沉积及 1 MeV 截断等仍不同于 FLUKA。旧的含 FLUKA 互补项的混合曲线不能验证独立总剂量。

独立重算 500 群表与原实测表逐字节相同。21×21 的初级连续积分深度剂量，全局绝对 MAE/RMSE 由 0.20810/0.24939 降至 0.07119/0.08595；峰高由 17.39947 降至 16.92085，参考为 16.71932（均以 MeV/cm/入射质子计）。在固定实测率和既有弹性跳跃时，11×11 的绝对 MAE 是 0.06482。改善后仍有系统偏差。

## 2. 核弹性对照

固定 FLUKA 无限制电子阻止本领 \(S\)、排除核事件后测得的 31 能点电子涨落 \(T\)、实测 \(\sigma_{101}\)、原库仑角扩散和其余输入。此处没有新增小角度投影近似。率 \(\sigma_{100}\) 用相同两份路径统计中的 ICODE 100 计数除以路程。分布用另外两份宽几何记录中的 112,268 个唯一匹配事件，取 \(E_{\rm out}/E_{\rm in}\) 及入/出方向夹角的余弦；在 10.36 MeV 入射能量箱内统计。

- 能量对照只以事件能量比做正向 P1 能群转移，方向保持固定。
- 联合算子使用一样的总率和能量边际，按转角分层保留各层各自的能量比分布。层内使用条件乘积离散，默认 8 角层、每层 4 极角代表值和 32 个均匀方位角。能量与方向的层间相关保留，层内的相关只近似表示。
- 角节点转移写在正向穿越粒子数上。若 \(J=q^{-3/2}\) 是穿越率的角权重，入射节点 \(i\) 到出射节点 \(j\) 的增益乘 \(J_i\sqrt{q_i}/J_j\)，前者来自计数变量转换和入射路程。反向、出图域和 1 MeV 截断各列一项，不把剩余方向重归一化。弹性反冲动能单列；没有把它作为局部初级连续剂量。

独立读回四套二进制表：两个分辨率的碰撞率完全相同，能量边际逐能群、逐 P1 模完全一致到约 \(1.25\times10^{-16}\) 的舍入差。两种模式的 13×13 GPU 短程验证通过：12 步、0.02 cm/步，弹性每一步粒子数残差绝对最大 \(5.6\times10^{-16}\)、能量残差绝对最大 \(1.45\times10^{-13}\) MeV/入射质子，全程粒子数账亦闭合。短程只验证算子和计分，不能用于判断 Bragg 峰。

额外构建了 21×21 的 16 层、8 极角、64 方位角输入作量化检查，未作为默认曲线。以 228.92–239.28 MeV 的箱为例，角–能混合矩 \(\langle(E_{\rm out}/E_{\rm in})(1-\cos\theta)\rangle\) 的偏差从 1.90% 降到 0.43%。在部分低能箱，默认角离散对少量后向事件的估计偏差更大，因此用独立后向和角边界账判断是否需要细化。输入检查不代替完整 GPU 网格结果。

## 3. 全程与角网格验收

先做 11×11 联合–能量对照，再做 21×21 同样两组。看初级连续 IDD 的峰高、峰深、R80、半峰宽、全 40 cm 及 0–6 cm 平台的绝对和各自峰归一化 MAE/RMSE，另算 11→21 两曲线之间的差。用两个独立 FLUKA 参考种子的首次正向 \(E\ge1\) MeV 穿越计数和能谱核对 6、20、28、32.56、33.20 cm；剂量用三个独立 FLUKA 种子的 BEAMPART。峰值降低只有同时得到同口径剂量和穿越谱支持，且不主要来自人工角域丢失，才算物理改善。如果角域账与改善相当，扩大角域时保持角步长再比较；通过后才考虑接回次级输运、验证独立总剂量。

[同口径与移除率复核](results/water230-joint-elastic-20261217/analysis/matched_score_audit.md) · [全程进度与误差表](results/water230-joint-elastic-20261217/analysis/primary_elastic_comparison.md) · [核的分辨率审计](results/water230-joint-elastic-20261217/analysis/kernel_resolution_audit.json) · [实时 11×11 联合运行日志](results/water230-joint-elastic-20261217/full/angle11-joint/run.log)

从仓库根目录复现（`--build` 需要一个尚未包含 `source/` 的工作目录，`--output` 也必须是新目录）：

```bash
fig=verification/figure9
work=$fig/results/water230-joint-elastic-20261217
py=$fig/venv/bin/python
"$py" "$fig/audit_water230_joint_elastic_baseline.py" "$work/analysis"
"$py" "$fig/run_water230_joint_elastic.py" "$work" --build
for n in 11 21; do
    "$py" "$fig/build_water230_joint_elastic.py" "$work/input/angle$n-joint" --angle "$n"
    "$py" "$fig/build_water230_joint_elastic.py" "$work/input/angle$n-energy-marginal" --angle "$n" --mode energy --strata 1
done
"$py" "$fig/audit_water230_joint_elastic_kernel.py" "$work"
for n in 11 21; do
    "$py" "$fig/run_water230_joint_elastic.py" "$work" --table "$work/input/angle$n-joint" --output "$work/full/angle$n-joint"
    "$py" "$fig/run_water230_joint_elastic.py" "$work" --table "$work/input/angle$n-energy-marginal" --output "$work/full/angle$n-energy"
    "$py" "$fig/compare_water230_joint_elastic.py" "$work"
done
```
