# Bone230 朝心双束：替换旧次级核移除计分

试验对象是桌面第 19 页同一初级、同一次级输运配置。桌面 PDF、原始曲线和输运碰撞系数不写回。上一步已将域内连续沉积 `S0`、旧的域内次级移除局部计分 `Ls_old`、反向和域外前向质子 CSDA 拆开；此处只替换 `Ls_old`。漏角直线输运没有建模再次反应，不在这次新局部计分的作用范围内。

独立标定在厚均匀 PBONE 中完成，使用 250 MeV 入射质子、两组各 200,000 历史、`HADROTHE`，记录入射质子在整个减速区的加权实际路径。对每个 `ICODE=101` 反应，以同一历史和反应坐标关联 `ENDRAW` 的局部沉积，零局部沉积的反应仍保留在反应计数和路径分母里。反应产物的 `GENSTK` 动能（质子、中子、γ、其余 `GENSTK` 条目）另行统计，不作为局部沉积；这份 `GENSTK` 统计也不包含独立重碎片栈，不是全反应能量闭合。标定不取球区 FLUKA 剂量，不拟合 IDD。得到

\[
\kappa_{101}(B)=\frac{\sum_{j:\,E_j\in B}Q_{j,\mathrm{loc}}^{(w)}}{\sum_{k}w_k\,\ell_k(B)}
\quad [\mathrm{MeV/cm}],
\]

其中分子是反应点 `ENDRAW` 已加权的能量。用 20 个细能群一箱，在标定箱中心之间插值，再取 500 个输运细群中心；两种子独立应用于同一 GPU 通量比较。`secondary_reaction_material_bands.csv` 保存原始合箱分子与分母，`secondary_reaction_coefficients.csv` 保存新计分系数和产物动能诊断系数。

GPU 只读记录冻结的 `d_F1,d_f_F1`，保留每个能群与横向 y 节点的两个物理角矩 `M0,M1`。对投影变量有 `sqrt(q)*q^(-3/2)=1/q`；角积分只计一次，z 和横向求积权重随矩保存，y 留给 AB 重分箱。用原有系数和两矩先重构旧 Ls：

\[
L^{\rm old}_s=\rho^{-1}\sum_g \sigma^{\rm old}_{c,t,g}
 \left(E_g\Delta E_gM_{0,g}+\frac{\Delta E_g^2}{6}M_{1,g}\right),\qquad
L^{\rm new}_s=\rho^{-1}\sum_g \kappa_{101,g}\Delta E_g M_{0,g} .
\]

新系数在每个细群内取常数，不用经验比例。把新的局部项接到原 `Primary + 初级独立局部101计分 + S0 + 漏角质子` 后，与保留旧 Ls、删掉 Ls、桌面 Total 对照。FLUKA 球区结果只用于计算差值。本次只调整计分，次级状态仍由旧移除系数产生，因此结果是冻结输运对照，不能当作完整反应闭合。后代带走的能量只输出诊断，不作为剂量直接加回。

复现步骤：

```sh
python3 verification/sphere/run_bone_secondary_reaction_calibration.py
python3 verification/sphere/run_bone230_secondary_reaction_moments.py
python3 verification/sphere/report_bone230_secondary_reaction_replacement.py
```

结果目录：`verification/sphere/results/bone230-dual-secondary-reaction-replacement/`。`--prefix` 在步进达到 19 cm 后可先报告 AB 0–18 cm 的**未归一化**积分：未读 slab 的最早 AB 深度为 18.274 cm，因而不影响该积分。峰归一化误差仅在 40 cm 完整输出和归档校验通过后计算。

已由 950 个完整推进 slab 核定的 0–18 cm 剂量积分（MeV/入射质子）：旧 Ls **1.113306**，新局部计分 **0.034010**；两个材料种子分别为 **0.034333、0.033688**。用新保存的通量反算旧 Ls，AB 逐箱最大差 **4.46×10⁻⁹ MeV·cm²/g/入射质子**。在保留现有漏角支路的同一 Total 上，原始积分差 GPU−FLUKA 由 **−5.681870** 变为 **−6.761166**。这次替换消除了不应留在反应点的计分，同时暴露剩余剂量缺口；它没有填补缺失的产物输运。

对同一个母通量，新独立材料表预测反应生成的质子、中子和 γ 在这些 AB 反应位置分别带出 **0.5764、0.1931、0.0375 MeV/入射质子**。这些数是出生动能，不能作为 0–18 cm 沉积直接相加，也不构成完整的反应能量闭合。

40 cm、2000 步完整重放已结束，旧计分与输运账本复现校验通过，导出 Primary 与归档 2000 箱逐项相同。补漏角、再用新局部项替换旧 Ls 后，0–18 cm 峰归一 MAE/RMSE 从 **1.910/1.967** 变为 **2.134/2.194** 个百分点，0–40 cm 从 **1.122/1.466** 变为 **1.224/1.607** 个百分点。相对 FLUKA 的原始峰高差基本不变（+2.140% → +2.139%）。完整曲线见结果目录下的 `bone230_secondary_reaction_replacement.pdf`，指标见 `metrics.json`。
