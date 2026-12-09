# 两项目角度 solver 的逐层交叉替换（2026-12-08）

**九组完整 Water230 对照已完成，全部使用旧 T。当前 PCG 在求解与旧 DST 完全相同的矩阵时能够重合；两项目实际积分 ψ₁、ψ₂ 的主要差异来自离轴 √q 能量推进，而不是 PCG 迭代误差。** 这定位了差异进入能谱的机制，尚不证明当前 full-metric 模型相对 FLUKA 已正确，也不构成删除 √q 的依据。

本轮取原始 S/T/loss 配置，与此前 `cross_project_psi/` 的实测 T、实测 sigma 配置不同。这里的数字不能与此前表格逐项相减。S 是共同的 GETLET stopping 表；T 是原有电子涨落公式，sigma 为原始水数据，无经验 T 表。未增加任何物理项，未修改 BFPn_GPU 仓库或替换锁定基线。

## 配置与控制变量

Water230，primary-only、关闭横向输运，Ny=Nz=1、横向宽0.6cm；均匀41×41角网格、[-1,1]²角域；500能群、E=1–260MeV；2000深度步、0–40cm。两边使用相同能量基函数、输入、入口质量归一和严格能量推进选项。

| 目录 | 角扩散 | 能量推进几何因子 |
|---|---|---|
| `old_dst` | 旧项目实际五点差分/DST | 1 |
| `flat_fd_flat_energy` | 当前 CN/PCG，换成与旧项目完全相同的五点矩阵 | 1 |
| `flat_fd_full_energy` | 同一五点矩阵、当前 PCG | √q |
| `flat_q1_flat_energy` | 当前 Q1 九点矩阵，G=I、W=I、χ=ψ | 1 |
| `flat_q1_full_energy` | 同一平直 Q1 矩阵 | √q |
| `full_flat_energy` | 当前完整 G、W=q⁻²、χ=√qψ | 1 |
| `full_full_energy` | 当前完整角扩散 | √q |
| `old_noangle` / `new_noangle` | 两边均关闭角扩散，入口沿轴向 | 各自原有能量算子；入口q=1 |

`flat_*_full_energy`、`full_flat_energy` 是分离机制的混合方程。正式原方程仍保留 √q。此因子同时缩放现有 S、T 和灾变损失推进，**不是本轮加入的新物理量**。其几何含义为 `ds/dx=√(1+u²+v²)`。关闭角扩散时轴向束的 q 恒为1，原来的 no-angle 比较因此不能测试离轴能量推进。

完整几何的积分谱取 J=∫q⁻³ᐟ²ψ dy dz du dv；平直角模型取其自身的小角积分∫ψ。另将所有模型的原始坐标积分一并保存，避免把测度转换隐藏为输运误差。旧诊断缺横向梯形权重，Ny=Nz=1时精确乘1/4；不是拟合归一化。

## 32.56 cm 的差异归因

下表为积分谱的相对L1差 `Σg|new-old|/Σg|old|`，分别计算ψ₁、ψ₂。它们**不是** IDD 的MAE/RMSE，也不是能量均值误差。不同控制对的L1差不能相加解释为误差占比。

| 控制对 | ψ₁ 相对L1差 | ψ₂ 相对L1差 |
|---|---:|---:|
| 相同五点矩阵、相同平直能量：当前PCG vs 旧DST | 0.000145% | 0.000140% |
| 仅开启√q能量推进，保留旧五点角矩阵 | **9.164461%** | **14.794965%** |
| √q已开启，仅把五点矩阵换成平直Q1 | 0.188139% | 0.329557% |
| √q已开启，仅把平直Q1恢复为完整角度度量 | 0.085285% | 0.256059% |
| 原旧项目 vs 原当前模型 | **9.139144%** | **14.842638%** |

全深度原旧/新模型谱差为ψ₁ **3.197490%**、ψ₂ **2.996280%**；只在旧五点角矩阵上恢复√q即产生 **3.187509% / 2.993111%**。因此在此配置、此积分谱口径下，√q路径耦合能够解释主差，角度矩阵和完整角度度量的增量较小。

同深度物理电流数量/条件平均能量：

| 模型 | N | 平均能量 MeV |
|---|---:|---:|
| 旧DST | 0.640893880 | 21.8050373 |
| 当前PCG、旧五点角矩阵、能量因子1 | 0.640893908 | 21.8050393 |
| 当前PCG、旧五点角矩阵、能量因子√q | 0.609613926 | 20.9371160 |
| 当前完整角度及能量几何 | 0.608841524 | 20.9468858 |

平均能量包含ψ₂项：`Σ(Eg*h*ψ1+h²*ψ2/6)/N`。不截负、不独立峰归一、不平移深度。

## 独立数值验证

1. **实际旧角度源码与当前PCG同进程、相同输入对比。** 覆盖11/21/41网格、5档角扩散强度、3个角平面（离散delta、平滑Gaussian、带符号振荡），非等距du/dv和rho=1.757；比较1步和25步。相同五点矩阵下，PCG/旧DST的最大全局相对L2差为1.373e−11。旧DST另与SciPy解析DST-I比较；平直Q1另与独立张量积有限元矩阵、SciPy稀疏直接解比较，最大相对L2差3.036e−12。
2. **完整输运的共同方程对比。** 相同五点矩阵和能量因子1时，两边全深度ψ₁/ψ₂差8.576e−7 / 1.006e−6。超过旧6位文本舍入界的最大绝对量仅2.82e−16。关闭角扩散的对照也在旧输出精度内重合。
3. **原始完整模型回归。** `full_full_energy` 与此前 `water230_angle_peak_mechanism/n41_full` 的全部8个捕获通道逐值一致；`full_flat_energy` 与此前对应控制也逐值一致，最大差均0。新增坐标积分诊断未改变输运。
4. **PCG审计和逐阶段捕获。** 所有当前完整运行真实残差<1e−9，无显著breakdown/maxiter失败。保存角步骤前、后及深度步末的带符号谱矩；角步骤保持能群独立。有限角域、零Dirichlet和带符号尾部意味着不能把每步积分变化一概当作严格粒子守恒失败。32.56cm完整角步骤ΔN=−2.107e−6，显著小于累计旧/新差0.03205；这不代表所有深度边界误差均已排除。

独立角测试中平直Q1与旧五点矩阵对高频、delta等输入可以有较大逐角状态差。这是**不同离散模板的敏感性**，不能直接称为实际束流积分能谱的误差；完整输运控制已显示两者在没有√q耦合时积分谱几乎相同。

## 对下一步修复的约束

现在应聚焦**角分布如何经√q转换为路径长度、能谱和停止数量**，而不是仅调整PCG容差。两个层次仍需分开：

- 是否正确实现原方程：进一步以固定离轴方向的路径长度重标度、独立参考验证√q进入S/T/损失的次数和系数，检查角变量及积分口径；仅有轴向no-angle对照不够。
- 是否充分解析角度/路径分布：验证实际减速轨迹的路径长度分布和低能宽角尾，特别是高阶矩。此前粗角网格高阶路径波动未收敛的证据仍有效，本次41网格交叉替换不能代替11→21→41的同方程收敛验证。

本轮没有找出可直接修复的PCG线性代数bug；不能为了让两项目重合而关闭原方程的√q，也不能将两项目差异当成相对FLUKA的误差来源已经确认。

## 产物与重现

- [三页对照PDF](angle_solver_bridge.pdf)、[ψ谱图](psi_bridge.png)、[分层差异随深度](difference_attribution.png)
- [各深度谱差](spectral_differences.csv)、[全深度谱差](global_differences.csv)、[状态矩](depth_state.csv)、[角步骤变化](angular_stage_changes.csv)
- [选定深度逐能群ψ](psi_coefficients.csv)、[完整摘要/回归检查](summary.json)、[独立角步骤验证](kernel_validation/validation.json)
- [运行](../run_angle_solver_bridge.py)、[独立验证](../verify_angle_solver_bridge.py)、[分析](../analyze_angle_solver_bridge.py)

```bash
verification/figure9/venv/bin/python verification/figure9/run_angle_solver_bridge.py --smoke
verification/figure9/venv/bin/python verification/figure9/run_angle_solver_bridge.py
verification/figure9/venv/bin/python verification/figure9/verify_angle_solver_bridge.py
verification/figure9/venv/bin/python verification/figure9/analyze_angle_solver_bridge.py
```
