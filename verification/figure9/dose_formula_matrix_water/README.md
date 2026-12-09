# Water230 / Water100：旧 T、11/21角网格、同一 ψ 的两种 dose 计分

**状态：四组完整计算完成。**

按用户最新要求只用旧 T，只报告 MAE/RMSE。每次完整 primary+secondary 输运结束一步后，两种公式读取同一份内存 ψ₁、ψ₂；不重算、不缩放 ψ。

**water230：continuous primary 在两种 dose 公式下，11→21 的 MAE/RMSE 均上升。仅去掉 dose 显式角度因子没有消除此现象。**

**water100：continuous primary 在两种 dose 公式下，11→21 的 MAE/RMSE 均上升。仅去掉 dose 显式角度因子没有消除此现象。**

## 归一化误差

MAE/RMSE 单位为百分点 pp；每条曲线截负后独立峰归一化。参考先在原生网格归一化，再插值到2000个求解深度。无深度平移，无振幅拟合。

| 算例 | 角网格 | 分量 | 完整公式 MAE / RMSE | 小角计分 MAE / RMSE |
|---|---:|---|---:|---:|
| water230 | 11 | primary_continuous | 1.344872 / 1.551306 | 1.668416 / 1.880058 |
| water230 | 21 | primary_continuous | 1.812226 / 2.002249 | 2.162883 / 2.385387 |
| water230 | 11 | total_eq108_109 | 0.741452 / 0.920582 | 1.067638 / 1.265527 |
| water230 | 21 | total_eq108_109 | 1.300243 / 1.515859 | 1.659869 / 1.922226 |
| water230 | 11 | primary_eq108 | 3.417957 / 4.063248 | 3.061640 / 3.670959 |
| water230 | 21 | primary_eq108 | 2.740930 / 3.341672 | 2.374708 / 2.933326 |
| water230 | 11 | secondary_eq109 | 50.843068 / 58.920351 | 51.011783 / 59.088560 |
| water230 | 21 | secondary_eq109 | 51.066404 / 59.168093 | 51.248210 / 59.350013 |
| water100 | 11 | primary_continuous | 0.938406 / 1.201455 | 1.243827 / 1.503949 |
| water100 | 21 | primary_continuous | 1.071715 / 1.325183 | 1.390923 / 1.659862 |
| water100 | 11 | total_eq108_109 | 0.462289 / 0.731088 | 0.600683 / 0.849539 |
| water100 | 21 | total_eq108_109 | 0.518567 / 0.730059 | 0.703628 / 0.944011 |
| water100 | 11 | primary_eq108 | 1.188404 / 1.496721 | 0.959191 / 1.254237 |
| water100 | 21 | primary_eq108 | 1.082573 / 1.363474 | 0.888786 / 1.163622 |
| water100 | 11 | secondary_eq109 | 42.090112 / 50.098013 | 42.254466 / 50.282641 |
| water100 | 21 | secondary_eq109 | 42.114304 / 50.135230 | 42.283787 / 50.325344 |

## 11→21 的 FLUKA 误差变化

负值表示加密后误差降低，正值表示上升；两层网格不能单独给出收敛阶。

| 算例 | 分量 | 公式 | ΔMAE / pp | ΔRMSE / pp |
|---|---|---|---:|---:|
| water230 | primary_continuous | full_angular | +0.467354 | +0.450943 |
| water230 | primary_continuous | small_angle_score_only | +0.494467 | +0.505329 |
| water230 | total_eq108_109 | full_angular | +0.558791 | +0.595277 |
| water230 | total_eq108_109 | small_angle_score_only | +0.592231 | +0.656699 |
| water230 | primary_eq108 | full_angular | -0.677027 | -0.721575 |
| water230 | primary_eq108 | small_angle_score_only | -0.686932 | -0.737634 |
| water230 | secondary_eq109 | full_angular | +0.223336 | +0.247741 |
| water230 | secondary_eq109 | small_angle_score_only | +0.236428 | +0.261453 |
| water100 | primary_continuous | full_angular | +0.133309 | +0.123729 |
| water100 | primary_continuous | small_angle_score_only | +0.147096 | +0.155913 |
| water100 | total_eq108_109 | full_angular | +0.056278 | -0.001029 |
| water100 | total_eq108_109 | small_angle_score_only | +0.102945 | +0.094472 |
| water100 | primary_eq108 | full_angular | -0.105831 | -0.133247 |
| water100 | primary_eq108 | small_angle_score_only | -0.070405 | -0.090615 |
| water100 | secondary_eq109 | full_angular | +0.024192 | +0.037217 |
| water100 | secondary_eq109 | small_angle_score_only | +0.029320 | +0.042703 |

## 原始绝对剂量误差

以下不截负、不做独立峰归一化；单位 MeV/cm/入射粒子。

| 算例 | 角网格 | 分量 | 完整公式 MAE / RMSE | 小角计分 MAE / RMSE |
|---|---:|---|---:|---:|
| water230 | 11 | primary_continuous | 0.209819 / 0.336282 | 0.238962 / 0.394415 |
| water230 | 21 | primary_continuous | 0.244332 / 0.401705 | 0.275710 / 0.469211 |
| water230 | 11 | total_eq108_109 | 1.096694 / 1.324479 | 1.133067 / 1.386829 |
| water230 | 21 | total_eq108_109 | 1.138708 / 1.410078 | 1.177880 / 1.479747 |
| water230 | 11 | primary_eq108 | 1.088147 / 1.206493 | 1.119889 / 1.240734 |
| water230 | 21 | primary_eq108 | 1.124788 / 1.245455 | 1.158896 / 1.286091 |
| water100 | 11 | primary_continuous | 0.177407 / 0.329535 | 0.178021 / 0.413310 |
| water100 | 21 | primary_continuous | 0.180596 / 0.331386 | 0.182808 / 0.425294 |
| water100 | 11 | total_eq108_109 | 0.514198 / 0.645497 | 0.582298 / 0.764525 |
| water100 | 21 | total_eq108_109 | 0.514679 / 0.651183 | 0.582434 / 0.774099 |
| water100 | 11 | primary_eq108 | 0.592213 / 0.702567 | 0.658049 / 0.776887 |
| water100 | 21 | primary_eq108 | 0.593143 / 0.702922 | 0.658181 / 0.781800 |

## 原始剂量与验证

`metrics.csv` 同时保留不截负、不独立归一化的绝对 MAE/RMSE（MeV/cm/入射粒子），以及共同 FLUKA 峰归一化后的 MAE/RMSE。这样不会由独立峰归一化掩盖幅值变化。原始 FLUKA GeV/cm 转为 MeV/cm。

完整模型采用2000深度步、500能群（1–260MeV）、14×14横向单元、8×8cm横向域、相同均匀投影角域 u,v∈(-1,1)，边界为零。Water230为0–40cm，Water100为0–10cm。令 q=1+u²+v²，仅 dose 中的 sqrt(q) 与 q^-3/2 变为1，合并权重由 q^-1 变为1；角输运、角积分节点和原 ψ 保留。旧 T 用于 primary 与 secondary，未加载实测 T 或新增物理项。

primary_eq108 含灾变损失，primary_continuous 不含；二者不能混称。secondary 参考是 FLUKA total-primary，非严格碰撞阶数计分。Water100 沿用前序实验的230MeV secondary表，未在本实验重拟合。

10步基线回归核对原 dose 和保存的 ψ 积分；关闭角扩散时轴上 primary 的两种公式完全相同。secondary 源本身可出射到轴外，因此不适用该轴上恒等检查。各完整运行核对原有基线、PCG真残差、输出有限性及文件哈希。`summary.json` 保存明细。

**本实验只能检验 dose 显式角度因子的影响，不能据此排除两种公式共有的能量算子、边界项或与 FLUKA 局部沉积定义的差异。**

## 文件

- `idd_comparison.pdf`：全域、峰区、原始剂量、两种公式之差和误差表。
- `idd_comparison.png`：continuous primary / total 的四组对照。
- `metrics.csv`、`grid_comparison.csv`：全部分量的指标及11→21变化。
- `metric_grid_comparison.png`：两种 dose 公式下的 MAE/RMSE 随角网格变化；`formula_grid_interaction.csv` 记录改公式前后加密误差增量的差。
- 各运行目录 `paired_idd_curves.csv`：原始/归一化曲线及插值参考。
- `energy_moments.txt`：每深度/能群的 total ψ₁、ψ₂ 坐标积分，并非完整相空间快照。
- `score_only.patch`、`run_manifest.json`：源码改动与全部参数/输入哈希。

## 复现

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_dose_formula_matrix.py
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_dose_formula_matrix.py
```
