# 局部系数实测与相对论系数对照（2026-12-07）

**后续独立验证：** [T 表推导、碰撞谱积分和新随机种子核查](theory_verification/README.md)。
**式（2）截断核查：** [逐历史三阶能损矩与净偏转相关](eq2_truncation/README.md)。
R(E) 的数值计算正确，但它是相对非相对论自由电子 Bohr 主项的比值；整体乘原束缚电子 T 的组合尚未验证，低能实测不支持将旧倍率表直接作为全能段修复。

本轮发现了可独立测量的系数偏差，并通过原方程的单因素 PCG 运行确认其中一部分确实影响 IDD。
尚未达到 MAE/RMSE 双双小于 1 pp。所有新增运行使用独立目录，原方程主线与锁定基线不变，未加入核弹性跳跃项。

## 主要结果

1. **S 均值已基本匹配。** 固定能量、单色平行束的水/骨薄层直接测量支持当前 FLUKA GETLET 输入；不支持用整体 S 倍率解释当前误差。
2. **原 T 的高能二阶矩低于 FLUKA 局部涨落。** 100 MeV 约低 10%，230 MeV 约低 26%。独立的电子碰撞相对论二阶矩因子预测约 1.111 和 1.273，基本解释其能量趋势，不需要 IDD 拟合。
3. **角系数也存在差异。** 原屏蔽 Rutherford 公式含非相对论 `mu*v*v` 分母；实验室系候选改为 `p*v` 后，PCG 的连续散射角矩更接近未经历核弹性的 FLUKA 群体，但完整 IDD 反而变差。局部物理与整体曲线必须分别检验。
4. T 候选将 Water230 的 MAE/RMSE 从 **2.186761/2.443098 pp 降至 1.647299/1.821534 pp**。深度减半与 61×61 角网格保留了改善，但仍高于 1 pp。

## 如何绕开完整 IDD 的混合归因

新 scorer 对单色、沿 +z 的 pencil beam 逐历史记录源能量/方向、薄层出口能量/方向、实际曲线路径、连续沉积、离散事件计数、出口位置及权重。
边界方向来自 BXDRAW，入口方向来自 SODRAW 的 FLKSTK；不通过轨迹弦方向或完整历史终点条件矩推断局部增量。
每历史保留一行，包括未正向出射的历史。

水 25/100/230 MeV 各用 0.001/0.005/0.02 cm、两个独立种子、每组 25 万历史，共 **450 万历史**。
骨 100/230 MeV 各用 0.005/0.02 cm、两个种子、每组 10 万历史，共 **80 万历史**。
水 5/10 MeV 各用 0.0001/0.0005/0.001 cm、两个种子、每组 10 万历史，再增加 **120 万历史**；正式独立样本合计 **650 万历史**。
较短的 5 万历史预检查与长运行共享种子，是同一随机流的前缀，不作为额外独立样本合并。

统计分别保留 `all_forward`、`no_nuclear` 和 `no_discrete` 三种口径。
`no_nuclear` 排除原 primary 的 ICODE100/101/其他离散事件，但保留 delta-ray 对总能损的影响；
`no_discrete` 再排除 ICODE103。比较 unrestricted S/T 时应使用包括显式 delta-ray 损失的前一种，不能用受限连续沉积的方差冒充 unrestricted T。

局部估计为 `mean(delta E)/mean(path)`、`var(delta E)/mean(path)`、`mean(1-n_in·n_out)/mean(path)`。
近轴扩散系数为 `rho*sigma_tr/2` 时，后一个量应趋向 `rho*sigma_tr`，每个正交方向分量的方差增长率也应趋向同一值。
切向分量、漂移、能损与连续沉积闭合均保留。误差棒为 40 个历史批次估计的 2 倍标准误，罕见大角尾的误差可能明显非 Gaussian。

以下取 0.02 cm、两个独立种子的平均；误差为约 1 SE。厚度有限，尤其 25 MeV 的 S 在层内随能量下降而增加，不能将其 0.76% 差异直接称为 S 输入错误。

| 材料、能量 | 实测 S / 输入 S | 实测 T / 原 T | 实测角矩率 / 原 rho*sigma_tr |
|---|---:|---:|---:|
| Water 25 | 1.00762 ± 0.00016 | 1.01419 ± 0.00193 | 0.73705 ± 0.01123 |
| Water 100 | 1.00128 ± 0.00045 | 1.10425 ± 0.00520 | 0.56669 ± 0.01246 |
| Water 230 | 0.99952 ± 0.00070 | 1.25976 ± 0.01038 | 0.45490 ± 0.01856 |
| Bone 100 | 1.00059 ± 0.00053 | 1.09653 ± 0.00748 | 0.62168 ± 0.02129 |
| Bone 230 | 1.00112 ± 0.00110 | 1.26557 ± 0.01649 | 0.49082 ± 0.02229 |

原 scorer 普遍使用固定静质量 `0.9382720813 GeV`，与本机 FLUKA 内部质量存在约 0.000229 MeV 的能量偏移。
完整束流问题中这一偏移很小，但除以极薄厚度会显著污染局部 S，因此正式 scorer 使用 `ETRACK-AM(1)`。
`exact_mass/` 是正式结果；外层首次预检查只保留作诊断，不进入上述统计。
无显式离散事件时，源到出口的能差与连续沉积闭合到浮点精度；显式 delta-ray 事件的差额另计。

## 不依赖 IDD 拟合的 T 候选

原代码的 T 主项为非相对论 Bohr 型常数，并附带束缚修正。
对自由电子碰撞，二阶矩由 `integral W^2 (d sigma/dW) dW` 给出。
对重带电自旋 1/2 粒子的碰撞谱，候选比值为

```
gamma = 1 + E/M
beta2 = 1 - 1/gamma^2
r = me/M
Wmax = 2*me*beta2*gamma^2 / (1 + 2*gamma*r + r^2)
R(E) = gamma^2/(1 + 2*gamma*r + r^2)
       * (1 - beta2/2 + Wmax^2/(6*(gamma*M)^2))
```

25/100/230 MeV 的 R 为 1.02585/1.11092/1.27344。该表由常数和能量生成，没有读取 FLUKA IDD、局部矩或旧拟合表。
诊断使用 `T_candidate = R(E)*T_old`；旧束缚修正保留，因此不是完整的 bound-electron 理论重建。
25 MeV 的局部实测略低于候选，不能把这一候选称为所有能量上的精确真值。

低能补充进一步限定了这一结论：5 MeV 的实测 T/原 T 在 0.9447–0.9571，10 MeV 在 0.9749–0.9812，多个薄层和种子趋势一致；
但仅加入相对论因子在这两处预测约 1.0042/1.0096。因此原 T 的低能问题与高能不同，不能统一按高能倍率修复。
原公式的束缚项使 Bohr 主项在 5/10 MeV 增大约 10.19%/5.88%，是下一步需要独立审查的候选来源。
完全去掉束缚项再加入相对论修正又会低估实测，不接受按局部数据任意减半或按 IDD 调整束缚项。

PCG 使用旧二进制的现有 `--primary-straggling-scale-table` 入口。
`--paper-strict` 会拒绝系数表，故显式保留其全部相关数值选择：`--paper-sipg-penalty`、禁用 bone stopping/straggling 修正，以及其他原有开关。
这不是更换能量离散算法；关闭候选时的前 10 步回归最大绝对差为约 4.97e-14。

## 角系数候选的边界

原公式的库仑长度为 `Z*e^2/(4*pi*epsilon0*mu*v^2)`。
隔离副本提供环境开关 `BFPN_COULOMB_LAB_MOMENTUM`，将分母中的 `mu*v^2` 换为实验室系 `p*v`；屏蔽项及角算子不变。
这同时去除了经典速度近似和约化质量对实验室角的直接代用，是物理推导候选，不是把角扩散任意乘 0.5。

核尺寸、核/库仑干涉、FLUKA 对离散核弹性与连续多重散射的划分、角尾统计尚未闭合，故**不将候选提升为已确认的角系数修复**。
薄层实测也不能证明当前 full-metric 角算子存在实现错误。

在 6 cm，PCG 的 mean(tan²theta) 从 0.00089458 降至约 0.00048473，FLUKA 未经历核弹性的条件样本为 0.00042116。
T 候选使同处能量方差从 1.75367 增至 1.89992 MeV²，FLUKA 该条件样本为 1.86955 MeV²。
这些是独立方向正确的核查，不意味着条件样本和全部 primary 的输运完全等价。

## Water230 PCG 实际对照

同一实测 sigma 输入、FLUKA S、primary-only、关闭横向输运，500 能群、41×41 sinh 角网格 alpha=3。
MAE/RMSE 为 0–40 cm、各自峰值归一化后的百分点，参考先在自身网格归一化再插值；沿用旧工具的截负约定，原始带符号剂量另保留。

| 配置 | 原始峰 MeV/cm | MAE pp | RMSE pp | J at 32.56 cm |
|---|---:|---:|---:|---:|
| 昨日实测 sigma 基线 | 18.601730 | 2.186761 | 2.443098 | 0.592586 |
| 仅 T 相对论候选 | 18.173069 | 1.647299 | 1.821534 | 0.583325 |
| 仅实验室系角候选 | 18.611067 | 2.312196 | 2.582755 | 0.605078 |
| T + 角候选 | 18.178583 | 1.777496 | 1.986251 | 0.595623 |
| 仅 T，深度步长减半 | 18.203412 | 1.685155 | 1.864273 | 0.583171 |
| 仅 T，角网格 61×61 | 18.176464 | 1.651429 | 1.826187 | 0.583376 |
| T + 角，深度步长减半 | 18.203237 | 1.806785 | 2.015624 | 0.595519 |

仅 T 的新独立剂量参考误差为 1.533438/1.696830 pp，结论相同。
所有运行通过有限性、行数、PCG 真实残差 <1e-9、无显著 breakdown/maxiter 检查。
T 的改善在已有两档深度和角网格中保留；尚未对新 T 完成能量网格及完整耦合输运验证。
32.56 cm FLUKA 原 primary 首次正向穿越约为 0.531155：T 候选仍明显偏高。
不能用当前结果声称核事件历史差异或总剂量问题已经解决。

## 与 BFPn_GPU 经验修正的关系

用户给出的路径实际为 `/home/xiaojin/projects/github/BFPn_GPU`。
已核查 `src/bfpm_solver.cu`、`docs/reproducibility_20261108_zh.md`、`docs/paper_vs_baseline_audit_20260920.md`、`docs/active_blockers_20260920.md`、`docs/bone_no_scale_parameter_trials_20260928.md` 和发布的 water T scale 表。

| 旧项目措施 | 能解释什么、不能证明什么 |
|---|---|
| Bone S 低能 ×1.03，至 230 MeV 退到 ×1 | 补偿射程；本项目已用材料 GETLET，不能重复叠加 |
| Bone T 固定 ×1.35 | 可能补偿部分展宽，但局部 100 MeV 约需 ×1.10、230 MeV 约 ×1.26，不能当普适真值 |
| Water energy-dependent primary T scale | 25/100/230 MeV 插值约为 1.326/1.250/1.495，与局部实测和自由电子理论均不同，不能直接移植 |
| FLUKA 拟合 secondary source / Q1 kernel | 约束 secondary 分布，不会反向修复当前解耦模型的 primary |
| primary dose exclude loss、不同 secondary ledger | 改变计分定义，不自动等价于 BEAMPART / total−BEAMPART |

旧项目同样记录了网格自收敛而 primary 不趋近 FLUKA，以及骨材料的谱/存活/射程不能同时靠一个倍率修好。
本轮结果提供了比“继续寻找倍率”更具体的解释：旧 T 的非相对论近似能造成一部分可测偏差，而经验表还可能混入核事件历史和计分误差的补偿。

## 下一步以什么证据推进

1. 低能薄层已确认原 T 略偏大；下一步从独立束缚电子模型推导其修正，明确 T 候选在整个峰区的适用范围，再做能量网格与 bone primary IDD 对照。
2. 从独立散射理论审查实验室角、质心角、核尺寸及 FLUKA 连续/离散划分，不能因当前 IDD 变差就否定局部角证据，也不能只按该证据直接定倍率。
3. 将完整 FLUKA primary 的残差按是否经历核事件分解，检验修正连续系数后仍有多少误差来自既有方程不能表示的非 Gaussian 历史。保持用户“不新增核弹性物理项”的约束；若模型有局限，明确量化，不伪装成有效死亡率。
4. 独立继续总剂量的内部转移/逃逸/非质子沉积能量账。primary 改善不能作为 water/bone 总 IDD 达标证据。

## 产物与复现

- 局部逐历史轨迹、输入、scorer、哈希/运行状态：`exact_mass/`，骨材料在其 `bone/` 子目录。
- 局部矩与误差：`exact_mass/moments.csv`、`exact_mass/summary.json`。
- [局部系数图](exact_mass/local_coefficients.pdf)。
- PCG 命令/输入哈希、指标、带符号剂量和谱矩：`pcg_controls/`。
- [PCG 对照图](pcg_controls/coefficient_controls.pdf)、`pcg_controls/metrics.csv`、`pcg_controls/state_moments.csv`。

仓库根目录，使用现有锁定基线与 FLUKA 4-5.2 安装：

```bash
verification/figure9/venv/bin/python verification/figure9/run_local_coefficient_audit.py --histories 250000
verification/figure9/venv/bin/python verification/figure9/run_local_coefficient_audit.py --material bone --energies 100 230 --thicknesses .005 .02 --histories 100000
verification/figure9/venv/bin/python verification/figure9/run_local_coefficient_audit.py --energies 5 10 --thicknesses .0001 .0005 .001 --histories 100000
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_local_coefficient_audit.py
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_relativistic_coefficient_controls.py
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_relativistic_coefficient_controls.py
```
