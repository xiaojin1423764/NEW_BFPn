# Figure 9 源码重算核查（2026-11-28）

当前固定基线：[water230 式 (112)+(113) 对照图](eq112_113_weak_reference_secondary/comparison.pdf)。
基线锁定清单及校验方法见[目录说明](eq112_113_weak_reference_secondary/README.md)。
后续 water230 结果应使用新目录，并以这份图及其原始剂量 CSV 为对照。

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
