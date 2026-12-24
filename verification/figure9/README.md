# Figure 9 源码重算核查（2026-11-28）

当前项目基线：[长方体初级 σ101 + 匹配的直接 101 次级质子源](CUBOID_BASELINE.md)。本页下方的旧 PCG、骨材料对照和其他方案保留为历史实验。

长方体方程逐项核查与修复（2026-12-10）：[核查报告及新构建入口](CUBOID_EQUATION_AUDIT.md)。
统一修复 PCG 共享内存竞争、secondary 截负选项、弱源最高输入群遗漏及横向 CFL 子循环；
S/T/loss、源投影、横向/角度输运与 Eq.10.8/10.9 dose 的独立测试通过。
历史源码与结果保留；后续计算使用报告中的新构建，不能据此宣称历史曲线已重算。

Water230 均匀角网格11/21/41的完整 IDD 自收敛（2026-12-08）：[结果与图](water230_angle_idd_convergence/README.md)。角网格间的 total 曲线 self MAE/RMSE 从11→21的0.6567/0.7548降至21→41的0.2894/0.3215 pp，拟合有效阶约1.42/1.47；但对 FLUKA 的 total MAE/RMSE 随角网格加密由0.7415/0.9206升至1.5654/1.8020 pp。primary Eq.108 对 FLUKA 则下降，primary continuous 上升。也就是说曲线间自差减小，但参考误差的趋势依分量而不同；不可把二者混为“角网格误差收敛到FLUKA”。

Water230 完整模型的关闭角度步对照（2026-12-08）：[均匀11×11/21×21结果及角度步开启/关闭直接比较](noangle_grid_dose/water230_partial/README.md)。使用原 solver、旧 T、primary+secondary 和横向输运；`--no-angle` 后 primary 的网格误差变化约 `1e−14 pp`，total 增加0.00115/0.00129 pp。角度步开启时对应增加0.55879/0.59528 pp。说明 primary 的网格依赖来自角度步，而 total 在角度步关闭后仍有很小的 secondary/角求积依赖。Water100 的21×21运行已按要求停止于第300步。

对“深度步继续加密是否会让误差回到 FLUKA”的核查：[Water230 depth 1000/2000/4000自收敛与FLUKA误差](water230_depth_energy_order_angle11/dose_vs_fluka/README.md)。同一角度11×11下，计算曲线的相邻自差按约二阶下降；total 对 FLUKA 的 MAE/RMSE 却由0.6333/0.8253升到0.7687/0.9469 pp。点对点 Richardson 外推的固定角度深度极限约为0.769/0.947 pp，与 Nx4000 接近。Nx2000的误差与本次角度步开启11×11精确相同。现有数据支持深度解在收敛到稳定曲线，但该曲线并未收敛到 FLUKA；角度维度的联合极限仍须单独验证。

最新角网格隔离检查（2026-12-08）：[关闭角度 solver 后均匀11×11/21×21的 Water230/Water100 IDD 误差](noangle_primary_grid/README.md)。旧 T、primary-only、无横向输运，四组运行确认角度 solver 调用为0。连续 primary 与 Eq.108、两种 dose 计分下，11→21 的 MAE/RMSE 变化均约为1e−14 pp；初始束流只占中心角节点，ψ积分历史差约1e−15。该结果仅说明关闭角扩散的隔离模型不会因角网格加密而改变，不能外推到完整模型。

√q能量推进核查（2026-12-08）：[生产能量算子的项级和离轴路径对照](offaxis_energy_audit/README.md)。从生产CUDA源码提取S/T/灾变移除算子并单独缩放，齐次关系 `L(√q)=√q L(1)` 最大缩放误差3.77e−14；coalesced/streaming两种GPU布局与CPU独立稀疏直接解差≤3.78e−15。Water100/230固定离轴方向完整ψ历史与轴向`s=√q·x`参考逐步一致，ψ相对L2约1.5e−14–2.9e−14；缓存/非缓存结果逐位一致。因此未发现√q重乘、漏乘或缓存错用。它解释了开角扩散后路径长度如何传到能谱，但角扩散建立的角分布/高阶矩仍待验证。[全能谱对照图](offaxis_energy_audit/same_step_path_identity.png)。

最新角度定位（2026-12-08）：[旧DST／当前PCG、角度模板／度量／√q能量推进的交叉替换](angle_solver_bridge/README.md)。九组完整Water230运行，全部旧T。相同五点角矩阵下PCG与旧DST独立角步相对L2差≤1.373e−11，完整积分ψ在旧文本精度内重合。32.56cm仅恢复√q能量推进即产生ψ₁/ψ₂谱差9.164%/14.795%，接近原旧/新模型9.139%/14.843%；角度模板、度量增量较小。原完整模型逐值回归最大差0。下一步聚焦离轴路径—能谱耦合的独立验证；未发现可直接修复的PCG线性代数bug，不以删除√q替代修复。[对照PDF](angle_solver_bridge/angle_solver_bridge.pdf)。

最新受控实验（2026-12-07）：[Water230 / Water100、11×11 / 21×21、同一 ψ 的两种 dose 计分](dose_formula_matrix_water/README.md)，四组已完成，**全部使用旧 T**。continuous primary 在两种公式下加密后 MAE/RMSE 均上升；仅 dose 的小角近似未消除此现象。原始绝对剂量误差也已保留；不能据此排除两公式共有的计分问题。[完整对照图](dose_formula_matrix_water/idd_comparison.pdf)，不改锁定基线。

最新状态核查（2026-12-07）：[new-bfpn 与 BFPn_GPU 的 ψ₁、ψ₂ 实际对照](cross_project_psi/README.md)。完成五组相同输入/关闭角扩散/旧经验T的完整运行；关闭角扩散时系数差异完全位于旧输出舍入界内，开启角输运后峰前谱差增大。两项目能量子问题一致，角输运和路径耦合仍需单独验证。

继续降低误差（2026-12-07）：[直接对 T*psi 做守恒二阶导数离散及边界对照](product_T_control/README.md)。名义 MAE/RMSE 从 1.6703/1.8473 小幅降至 1.6614/1.8386 pp；半步下保留约 0.01 pp 改善，绝对 MAE 略升，存活率主差仍在。T no-flux 对照几乎无影响；未提升为新基线。

最新修复试验（2026-12-07）：[独立薄层实测 T 输入修正](measured_T_repair/README.md)。五组完整 PCG 对照保持原方程；名义表 MAE/RMSE 为 1.6703/1.8473 pp，步长减半后 1.7087/1.8909 pp，较原 T 对照改善，但与此前自由电子 T 几乎相同，停止数量主差尚未解决，未替换锁定基线。

最新阶段记录（2026-12-07）：[同一 primary 核弹性能损—角度联合历史核查](primary_joint_history/README.md)。
新增 40 万历史、112,268 次唯一匹配核弹性事件：短实际路径的提前停止由大能损主导；近正常实际路径的峰前停止，能损射程项与路径弯曲项相当。这是历史预算，尚非 PCG 误差的因果比例。
前序 [primary 事件历史、停止数量及宽域归因](primary_history_attribution/README.md)显示，当前峰区主要是停止/range-out 数量不足；宽域对照不能消除，非弹性移除量已接近。
前序 [局部系数实测、相对论 T 与角系数单因素对照](local_coefficient_audit/README.md)。
独立薄层证据支持高能 T 的系统偏差；理论候选将 Water230 primary MAE/RMSE 降至约 1.65/1.82 pp，尚未双双低于 1 pp。
前序方案与约束见 [2026-12-06 阶段记录](PCG_FLUKA_STATUS_AND_NEXT_STEPS.md)。
当前主线保持原方程结构，仅按独立数据核查/修正原有系数；新增核弹性能量转移项已按用户要求暂停。
仅改 sigma_c,t 的多分箱、独立采样及角度/深度加密对照尚未解决误差不递减或稳定双误差低于1pp的问题。

当前固定基线按材料区分：[bone100/bone230 改进计算路径](BONE_BASELINE.md)
使用 centered FD、弱形式次级源与 FLUKA PBONE \(S(E)\)，均取 11×11；
[water230 式 (112)+(113) 对照图](eq112_113_weak_reference_secondary/comparison.pdf)
及其[锁定说明](eq112_113_weak_reference_secondary/README.md)继续用于水材料。
后续对照应使用对应材料的锁定运行和原始剂量文件，并写入新目录。

Water230 峰值加密与 dose 记账的后续核查见
[CN/Strang 子步能量账及修复对照](water230_depth_energy_order_angle11/discrete_energy_ledger/README.md)。
深度 1000/2000 网格的真实 CN 峰区积分几乎不变；此前步末剂量曲线的积分变化
不能直接解释为沉积能量增加。已修复完整耦合路径中 `--no-spatial-clipping`
未传给 secondary 的问题，并完成两套网格验证；该修复影响很小，尚未解决
与 FLUKA 局部沉积计分的物理定义差异。锁定历史基线保留。

角网格如何影响峰高的受控实验见
[angle solver 与能量耦合机制](water230_angle_peak_mechanism/README.md)。
关闭横向输运和 secondary 后，11/21/41 网格仍改变 primary 峰高；
去掉能量输运及匹配计分的显式 `sqrt(q)` 耦合后，这一依赖几乎消失。
固定能量的独立角扩散实验进一步显示，粗网格对路径长度波动的误差远大于
平均路径修正的误差。这些是机制对照，不是替换正式物理模型的修复。
进一步的 [61×61 加密、角域及时间步验证](water230_angle_peak_resolution/README.md)
显示 41→61 峰高变化缩至 0.153%，角半步仅改变峰高约 0.00256%；
缩小角域会引入低能宽角尾部损失，不能直接替代角网格加密。
[中心加密的非均匀角网格实验](water230_angle_peak_nonuniform/README.md)
已同步重建 Q1 刚度、节点质量、能量几何因子和剂量权重；
强中心加密的 41→61 峰高变化缩至约 0.0203%，宽角域保留。
当前实现仍限于 primary-only、无横向输运的隔离机制验证。
后续已完成 [41×41中心加密的完整pri/sec模型](water230_nonuniform_full_angle41/README.md)，
包括横向输运、次级源面积适配和完整0–40 cm IDD。
Total MAE/RMSE为1.6642/1.9081 pp，较历史均匀41的1.5654/1.8020 pp略增；
中心加密改善角离散，但没有解决FLUKA偏差。

最新 water230 式(112)+(113)的完整受控对照见
[源表与弱投影核查](fixed_score_investigation/README.md) 和
[对照图](fixed_score_investigation/source_rewrite_comparison.pdf)。
独立 source 表使 total 最大差从3.734降至1.861个百分点；
新弱投影使RMSE降至0.921个百分点，但最大差为2.020个百分点。
目标PDF的230 MeV primary明确删除了灾变损失计分，
与本轮严格式(112)的primary定义不同。下文是更早阶段的配置重建记录。

后续算法审计发现：本页原配置的横向域只有 1×1 cm，与 FLUKA 的 8×8 cm 不同，显著放大了 230 MeV 的峰归一化平台差。水 230 MeV 扩域诊断将 primary 最大差从 16.88 降至 4.84 pp；该宽域试算尚未做空间网格收敛。正式材料计分与旧诊断计分也应区分。详见 [完整算法审计](ALGORITHM_AUDIT.md) 和 [诊断对比图](algorithm_audit.png)；下面原数据仍仅对应原配置。

## 结论

当前提供的源码可以编译并在 RTX 5080 上完成四组完整计算，但在下述重建配置下不能完整复现目标 PDF 第一页的 NEW-BFPn 红线。峰位和 R80 大体接近，230 MeV 前段剂量形状明显不符。不能将“能运行”或“峰位相近”视作整幅图复现成功。

目标：`../../original_pdf_page18_figure9_plus_new_bfpn_no_scale.pdf` 第一页；该页红线的 R80 与 PDF 中 11×11 附表吻合（提取误差约 0.03 mm 内），本次完整计算使用 11×11。21×21 只增加了脚本入口，本次未运行，不能宣称复现了第二页的角度收敛表。

## 相对 PDF 红线的实测差异

| 算例 | 分量 | 最大差 / pp | RMSE / pp | ΔR80 / mm |
|---|---|---:|---:|---:|
| water100 | primary | 2.915 | 1.571 | -0.0035 |
| water100 | total | 2.171 | 1.069 | -0.0473 |
| water230 | primary | 16.883 | 6.268 | +0.0073 |
| water230 | total | 9.514 | 3.500 | -0.1366 |
| bone100 | primary | 0.823 | 0.504 | -0.0001 |
| bone100 | total | 2.368 | 0.765 | -0.0003 |
| bone230 | primary | 18.779 | 7.120 | +0.0834 |
| bone230 | total | 13.817 | 5.830 | +0.1118 |

pp 为归一化剂量的百分点；ΔR80 = 本次重算 − PDF 红线。曲线均截负后各自按自身峰值归一化，不平移、不拟合射程。逐点差在 PDF 矢量折线顶点上计算，不是连续曲线的严格上界；RMSE 为顶点等权统计。SVG 简化和坐标舍入使微小误差不能解释为原始求解器的精度差。边界坐标允许 1e-4 cm 舍入误差，使用端点值插值。

## 计算与验证

- 本机 CUDA 12.8 编译，CUDA 12 Python wheel 提供 cuBLAS/cuSPARSE；GPU 为 RTX 5080。旧报告中的 GPU 不可用及缺库问题已解决。
- 重新编译 `build-local/bfp_full_metric_solver`；角模块的 host 对称性、二阶收敛、GPU Eq.(102a) 能量矩和 PCG-CN 测试通过。
- 四组均完成 2000 深度步，网格 Ny=Nz=10、Ng=500、Nmu=Nom=11、Lx=time=40、Ly=Lz=Lu=Lv=1、sigma_E=1、sigma_yz=0.1、E_min=1。所有输出有限，共 2000 行。
- S=T=1；显式关闭骨 stopping 修正及 straggling 修正；paper-strict、Eq15 straggling、严格能量因子缓存；关闭截面标定及空间截负；secondary-eq24-formula、total-primary-exclude-loss；仅 230 MeV primary-dose-exclude-loss。
- 输入物理表来自 `../../../BFPn_GPU/BFPn_CPU_Solver/{water,bone}`，FLUKA 来自该仓库 `fluka_inputs/paper_homogeneous/`。沿用归档配置：secondary/source 与 primary/loss 使用同一套表；求解器会提示这不构成独立的次级源物理验证。
- 所有 total 以及 100 MeV primary 与 `docs/projected_boltzmann/results/*_angle11_secondary_source_moment` 中归档结果的最大绝对差不超过 4.2e-17。230 MeV primary 按目标要求去掉 loss 计分项，故与旧 primary 不同；total 保持与旧输出一致。见 `archive_comparison.json`。
- 用 BFPn_GPU 源码重新应用当前 overlay 补丁成功。生成的 energy/angle/transport/collision 源码与归档逐字节一致；main 的帮助/日志及 bfpm 中额外布尔条件差异不改变本次 eq24 参数路径，见 `regeneration_check.json`。

## 仍未确定的来源

PDF 引用 `angle21_fluka_pic_20261118/angle11_vs21_fluka_pic_metrics.csv` 和配套 `sources.json`，两个项目中未找到。这意味着红线对应的确切源码版本、源项修复和完整运行来源尚不能校验。本次配置由随包日志重建；结果不能证明所有可能配置均无法复现，也不能证明求解器物理模型错误。当前证据支持：提供的实现与已恢复配置尚不足以复现该红线。后续应先恢复目标输入/源码来源，再核查 primary 计分及 secondary source/ledger 定义，不能靠调整幅值或射程消除差异。

## 产物

- `comparison.png` / `comparison.pdf`：FLUKA（黑）、PDF 红线（红）、本次重算（蓝）叠加图。
- `comparison_metrics.csv`：八条曲线相对 PDF 与 FLUKA 的差异。
- `runs/<case>/`：本次 IDD、计时、日志、源核审计和 `run_manifest.json`（命令、物理表、源码与二进制 SHA-256）。
- `target/*.csv`：从 PDF 第一页 SVG 提取的红色矢量折线。

## 重复运行

在 `new-bfpn` 根目录执行：

```bash
cmake -S verification/figure9 -B verification/figure9/build-local -DCMAKE_BUILD_TYPE=Release
cmake --build verification/figure9/build-local -j 4
verification/figure9/build-local/test_full_metric_angle
verification/figure9/venv/bin/python verification/figure9/run_cases.py --smoke
verification/figure9/venv/bin/python verification/figure9/run_cases.py
verification/figure9/venv/bin/python verification/figure9/compare.py
```

可用 `--case water230` 等选择单组；可用 `--angle 21` 另写到 `runs_angle21/`，然后 `compare.py --angle 21`，但不能直接拿该结果当作第一页 11×11 的复现。烟雾测试使用 2 步 / 0.04 cm，保持正式步长 0.02 cm，仅验证运行，不与目标曲线比较。
