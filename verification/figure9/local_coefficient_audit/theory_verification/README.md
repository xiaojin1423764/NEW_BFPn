# T 修正表的独立计算验证（2026-12-07）

**结论：表中的自由电子相对论因子 R(E) 计算正确；把它直接乘到包含束缚项的整个原 T 上，没有得到完整的理论或低能实测验证。此前直接推荐整张倍率表作为修复过早，应保留为诊断候选。**

本轮使用文献公式、独立碰撞谱积分、表格插值核查和新的随机种子验证，而非重复画原 IDD 曲线。
没有修改锁定求解器和正式物理输入。

## 文献公式及归一化

- [Geant4 Physics Reference Manual：Hadron ionisation，式 (170)/(177)](https://geant4.web.cern.ch/documentation/dev/prm_html/PhysicsReferenceManual/electromagnetic/charged_hadron_incident/hion.html#equation-hion-i) 给出最大电子能量转移与重带电粒子的微分碰撞截面。质子自旋为 1/2。
- [Geant4：Energy loss fluctuations，式 (38)](https://geant4.web.cern.ch/documentation/dev/prm_html/PhysicsReferenceManual/electromagnetic/energy_loss/fluctuations.html#equation-sig-fluc) 在 unrestricted 情况 `Tc=Tmax` 下给出不含微小自旋项的同一二阶矩。
- 原论文 `2504.00340v1.pdf` Appendix A.2、式 (27) 给出当前代码中的非相对论主项加束缚电子修正，引用 Williams (1932)。

网页原文及 SHA-256 已保存在本目录和 `verification.json`。Geant4 是此处对自由电子谱公式的交叉核查，不是对 FLUKA 内部涨落模型的声明。

令 W 为单次向电子转移的能量，单位 MeV。每电子的截面为

```
d sigma/dW = 2*pi*re^2*me / beta^2
             * [1 - beta^2*W/Wmax + W^2/(2*Etotal^2)] / W^2
```

自由电子方差增长率为 `Ne * integral_0^Wmax W^2 (d sigma/dW) dW`，所以

```
T_free_rate = Ne * 2*pi*re^2*me/beta^2
              * Wmax * [1 - beta^2/2 + Wmax^2/(6*Etotal^2)]
T_Bohr_rate = Ne * 4*pi*re^2*me^2
R = T_free_rate / T_Bohr_rate
```

这里 `Ne = rho*NA*sum(w_i*Z_i/A_i)`，率的单位为 MeV²/cm。
求解器所需质量系数为 `T_free_mass = T_free_rate/rho`，单位 MeV²·cm²/g；方程中再乘 rho。
能量 Fokker–Planck 项为 `rho/2 * partial_E^2(T psi)`，因此方差增长率是 `rho*T`，没有额外的 2。

微分截面在真实原子中的适用条件是能量转移远大于束缚能。积分至零在这里定义理想自由电子模型；它不能替代低能原子激发、束缚电子和壳层修正。

## 独立积分与表格验证

实现见仓库 `verification/figure9/verify_straggling_theory.py`。
它从微分截面直接做 SciPy 自适应积分，使用独立的 Wmax 运动学表达式，没有调用 R(E) 来计算数值积分。

| 检查 | 结果 |
|---|---:|
| 66 个能量点，数值积分与 R(E) 公式的最大相对差 | 6.66e-16 |
| 去掉自旋项后的积分与 Geant4 unrestricted 方差式 | 相对差 <2e-13 |
| 自旋项在 1–260 MeV 的最大相对贡献 | 5.97e-8 |
| 原表 10001 个节点与公式比较 | 相对差 <2e-15 |
| 100003 个探针点的线性插值最大相对误差 | 9.49e-11 |

以上证明了数值计算及系数归一化，没有证明将自由电子近似组合到原束缚电子模型的方式正确。

## 新独立种子与局部实测

新增随机种子 3231207：100/230 MeV，0.005/0.02 cm，每组 50 万历史，共 **200 万历史**。
这些数据没有参与任何公式或表格生成。此前同种子的较短前缀不会被当作独立样本合并。
本轮同时保留已有水低能和骨材料对照。正式独立样本累计 850 万历史，不计短预检查的重复前缀。

以下水材料显示最厚一档薄层的比较，误差为约 1 SE；高能各合并三个独立种子的 100 万历史。有限厚度、选择条件和批次误差估计仍有系统限制。

| 能量 MeV | FLUKA T / 原 T | 原倍率表 R：即旧候选 T / 原 T | 自由电子绝对 T / 原 T |
|---|---:|---:|---:|
| 5 | 0.95073 ± 0.00329 | 1.00424 | 0.91140 |
| 10 | 0.97571 ± 0.00351 | 1.00960 | 0.95353 |
| 25 | 1.01419 ± 0.00193 | 1.02585 | 0.99785 |
| 100 | 1.10222 ± 0.00346 | 1.11092 | 1.10053 |
| 230 | 1.26148 ± 0.00690 | 1.27344 | 1.26673 |

骨材料在 100/230 MeV 的实测比值分别为 1.09653 ± 0.00748、1.26557 ± 0.01649；自由电子绝对公式预测 1.09701、1.26440。
因此高能偏差的自由电子相对论解释获得独立支持；低能既不支持直接乘 R，也不支持简单删去全部束缚项。

## 为什么不能直接把 R 乘整个原 T

写成 `T_old = T_Bohr * (1+B_old)`，当前表的用法等价于

```
T_candidate = T_Bohr * R * (1+B_old)
```

积分实际给出的只是 `T_free = T_Bohr*R`。整体乘法还暗含了“束缚贡献也按同一 R 缩放”的假设。
即便暂时假设束缚贡献保持原值，加法组合也应是 `T_free + T_Bohr*B_old`，与乘法相差 `T_Bohr*B_old*(R-1)`。
本目录 `local_T_comparison.csv` 同时保留乘法、加法和自由电子三种量；**加法也只是用于揭示组合假设，并非经过验证的束缚电子模型**。

5/10 MeV 的原束缚项约为 Bohr 项的 10.19%/5.88%，低能实测位于纯自由电子和原束缚模型之间。这里需要独立的原子模型，不接受从 IDD 或本表倒拟合一个束缚项倍率。

## 独立绝对 T 表和复现入口

本目录新增 `water_free_electron_absolute_T.csv` 和 `bone_free_electron_absolute_T.csv`，值为自由电子公式的质量系数，使用 `--primary-straggling-absolute-table` 接入。
它们用于区分“绝对自由电子公式”与“对原 T 乘倍率”两种诊断，尚未作为全能段生产输入。
Water230 的独立绝对 T 运行写入 `../pcg_controls/free_electron_absolute_T/`，运行状态、命令和哈希均保留；局部低能不匹配不会因 IDD 改善而被视为解决。

实际 PCG 结果（相同原方程、500 能群、41×41 角网格、2000 深度步、实测 sigma、FLUKA S、primary-only、无横向输运）：

| 配置 | MAE pp | RMSE pp |
|---|---:|---:|
| 原 T | 2.186761 | 2.443098 |
| R 乘整个原 T 的旧候选 | 1.647299 | 1.821534 |
| 直接使用独立积分对应的自由电子绝对 T | 1.667043 | 1.843645 |

绝对 T 的两组 PCG 真实残差均小于 1e-10；没有显著 breakdown/maxiter。它保留了大部分 IDD 改善，但仍未双双小于 1 pp。
旧乘法候选的 IDD 略好，不能据此证明其束缚项组合正确；局部证据的判断独立于这个全曲线排名。
这里尚未对新的绝对 T 完成网格收敛或 bone IDD 验证。

复现计算：

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/verify_straggling_theory.py
```

加 `--run-pcg` 可复现绝对 T 的隔离 PCG 运行；随后运行 `analyze_relativistic_coefficient_controls.py` 汇总曲线和指标。

输出包括 `collision_spectrum_integral.csv`、`local_T_comparison.csv`、`selected_layers.csv`、`verification.json` 和 [理论与局部实测对照图](T_theory_vs_local.pdf)。
