# Water230：正权重电子能损转移与 40 cm 一维验证

本页接续 [500 能群 P1-DG 试验](p1dg_followup.md)。验证使用 Water230 完整联合源对照的 `S` 和实测 `T` 输入表、230 MeV 入射和 `σ_E=1 MeV`，能量区间为 1–260 MeV。只推进一维电子能损；没有核反应、角输运、横向逃逸或 δ 电子输运。图里比较的是质子传给电子的局部能量，不能当作与 FLUKA `DOSE` 同口径的总局部沉积。

## 离散方法和验证

在每个原 500 能群内按需要细分。硬事件在物理目标能量 `E−W` 的两侧能量节点之间按线性权重分配。权重非负、和为 1，并精确保留目标的平均能量；在接收节点处切分求积，再用同一截面的解析碰撞矩独立核对。分配在二阶矩中增加的量为 `λ(1−λ)h²`，其中 `h` 为接收节点间距、`λ` 为右节点权重。对照 A 用原 `S,T`；对照 B 的软算子扣除**实际离散硬转移**的一、二阶矩，因此两组的总 `S,T` 在离散节点上也相同。用同一份 `∫S(E)ψ dE` 对两组计分，没有再加一遍硬能损。

令 `h₋,h₊` 为当前节点到低／高能相邻节点的距离，`S_s,T_s` 为扣除硬项后的均值和方差增长率。软算子低／高能转移率是 `(T_s+h₊S_s)/(h₋(h₋+h₊))` 与 `(T_s−h₋S_s)/(h₊(h₋+h₊))`。局部细分保证 `T_s−h₋S_s≥0`，并在构建矩阵后逐节点验证。进入 1 MeV 吸收节点的质子仍计入粒子数账；能量账计算 1 MeV 以上的能量。顶部 260 MeV 的吸收人口低于 `10⁻¹⁹⁰`。

在 99,101 节点、`Wc=0.05 MeV` 下，230 MeV 附近 `σ_E=1、0.2、0.05 MeV` 的高斯谱以及偏在原能群一边的三角谱，其硬二阶矩误差均约 `0.0059%`。全能区硬二阶矩过估量最大为总 `T` 的 `0.0161%`，扣除后最小 `T_soft=0.00973 MeV²/cm`。软＋硬组合逐节点的一、二阶矩残差分别不超过 `1.14×10⁻¹³ MeV/cm` 和 `4.17×10⁻¹⁷ MeV²/cm`。硬碰撞的 SSPRK2 步保留非负；软算子生成矩阵的转移率非负，但其 Crank–Nicolson 时间步并不保证严格非负。

直接用 0.02 cm 步长试跑时，99,101／129,523 节点的最大负概率质量分别约 `1.4×10⁻⁷`／`1.9×10⁻⁷`，未通过事先设定的 `10⁻⁸` 数值门槛。把步长改为 0.01 cm 后，99,101 节点的最大负概率质量为 `9.75×10⁻¹¹`，能量账差为 `7.41×10⁻¹¹ MeV/入射质子`。全程保留这些微小负值用于诊断，没有裁剪或归一化状态来强行通过守恒检查。

## 40 cm 对照结果

`Wc=0.05 MeV` 恢复了薄层所测三阶矩的主要部分。下表只改变能量分辨率或只改变深度步长，结果保留了约 0.4% 的峰高下降和约 0.1 mm 的远端移动。R80 在各自峰后的下降沿测量；误差是两种电子算子之间的曲线差，并非相对 FLUKA 的误差。

| 能量节点 | 步长 (cm) | 峰高变化 | R80 位移 (mm) | 各自峰归一化 MAE / RMSE（百分点） | 局部最大差（百分点） | 最大负概率质量 |
|---:|---:|---:|---:|---:|---:|---:|
| 99,101 | 0.010 | −0.40185% | +0.095615 | 0.10158 / 0.15129 | 1.06519 | `9.75×10⁻¹¹` |
| 129,523 | 0.010 | −0.40186% | +0.095620 | 0.10159 / 0.15129 | 1.06522 | `3.34×10⁻⁹` |
| 99,101 | 0.005 | −0.40655% | +0.097318 | 0.10287 / 0.15344 | 1.08252 | `7.01×10⁻¹⁹` |

`Wc=0.10 MeV` 的细能量网格、0.01 cm 步长结果为峰高 −0.384%、R80 +0.0917 mm、全深度差 0.097/0.145 个百分点、远端局部最大差 1.021 个百分点。三个通过的一维算例，其能量账差均低于 `10⁻¹⁰ MeV/入射质子`。绝对和归一化能量转移曲线见[对照图](results/positive_jump/water230_primary_sigma1.pdf)。

## 接入完整方程时的限制

这个一维对照用了远多于现有 500 群的自由度。把 129,523 个能量节点原样用于 14×14×21×21 全角度状态，一个双精度标量场就需约 **89.6 GB**，还未计入主／次粒子和工作数组。不能把此原型直接当作正式计算方案。对细能量网格保存的 6 个深度的较宽谱做一次 500 群 `P1` 压缩，`Wc=0.05 MeV` 的方差变化绝对值不超过 `3.6×10⁻⁶ MeV²`；不证明每步重投影或者单群窄谱也能守恒和保正。[原 500 群压力测试](p1dg_followup.md)已经说明后两点不能假定成立。

下一步若要做完整角网格实验，应先在独立一维原型验证一种可承受的表示：利用现有 `P1` 求解软算子，仅对硬尾部引入局部细表示，并用同一代表性的峰前谱检查**每步**投影后的一阶、二阶矩、非负性及 0.02 cm 外步长下的子步收敛。通过后再改完整 CUDA 的能量子步，先 11×11 后 21×21；固定联合源、核项和 `S,T`，比较绝对峰高、R80 与同口径 MAE/RMSE。当前验证未改正式求解器，也不能解释 21×21 的全部峰高偏差。

复现（仓库根目录）：

```bash
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python \
  verification/figure9/validate_eq2_positive_jump.py --dx .01 --tag water230_primary_sigma1 --plot
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python \
  verification/figure9/validate_eq2_positive_jump.py --safety .85 --dx .01 --tag water230_depth_check
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python \
  verification/figure9/validate_eq2_positive_jump.py --safety .85 --dx .005 --tag water230_depth_refined
verification/figure9/venv/bin/python verification/figure9/validate_eq2_positive_jump.py \
  --inspect-spectra verification/figure9/local_coefficient_audit/eq2_truncation/results/positive_jump/water230_primary_sigma1_spectra.npz
```

逐项结果：[细能量网格](results/positive_jump/water230_primary_sigma1.json)、[能量分辨率对照](results/positive_jump/water230_depth_check.json)、[深度步长对照](results/positive_jump/water230_depth_refined.json)及[500 群单次压缩](results/positive_jump/p1_compression.json)。
