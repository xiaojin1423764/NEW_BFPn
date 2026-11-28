# Water 230 MeV：源表与源投影的完整对照

四组均使用 Nx2000、Ny=Nz=14、Ng500、角11×11，横向域8×8 cm，S=T=1。
primary 按式 (112)，secondary 按式 (113)，先相加原始剂量再归一化。
本轮只计算 water，未计算 bone。

## 完整结果

| 源项配置 | total 最大差/百分点 | total RMSE/百分点 | R80 差/mm |
|---|---:|---:|---:|
| 原源核，共享 primary/loss 表 | 3.734438 | 2.007758 | -0.320012 |
| 原源核，参考仓库独立 source 表 | 1.861473 | 0.967323 | -0.160931 |
| 新弱投影，独立 source 表 | 2.019893 | 0.921044 | -0.106118 |
| 新弱投影，补独立表单个缺失mu（仅诊断） | 2.019550 | 0.920677 | -0.105921 |

新弱投影的完整运行耗时585.54秒，2000行全部有限。
其最大差位于6.80 cm，曲线比目标低2.019893个百分点。
原核配独立表的最大差位于32.88 cm；因此新实现改善峰区和RMSE，
却未改善全域最大误差，不能宣布红线已经复现。

四组 primary 原始输出逐字节一致，SHA256均为：
`47514134030087632b0ebcde56d5380d47cf305dc5f615f21c37fc83def4be0f`。
源表和源核改变 secondary，不影响当前解耦的 primary 方程。

## 已修复的源核问题

旧核强制至少降一个能群，无法达到零能损时的同格极限；旧E2还是相邻输出行差分，
不能作为输入DG斜率的投影。此前仅在GPU乘法中补上 `E2*f/3` 的尝试不完整，已废弃。

新实现对输入能群做Gauss弱投影，对输出能群解析积分指数分布，允许同格转移；
用输入坐标投影计算斜率核，并在两个能量半步保留primary端点斜率。
均值在端点分别截负，斜率保留符号；两者均乘输入角q^-1权。输出Q2依文档Remark 1取零。

实现位于 `docs/projected_boltzmann/solver/cuda/`：
`projected_source_energy.hpp`、`projected_source.cuh`、`patch_weak_source.cmake`。
通过 `--projected-source-weak-form` 启用，默认保留原路径，便于复核旧结果。

验证包括：

- GPU与独立Gauss模态积分最大差2.22e-16；
- CPU源核质量、斜率列和、非负端点及零能损极限通过；
- 完整网格两步关闭开关时，total与冻结基线最大差0；
- 新核活动列质量残差1.39e-16，斜率列和残差2.02e-17；
- 原生CMake从只读BFPn_GPU重新集成、Release编译及两个host测试通过；
- 原生集成与诊断副本的两步total最大差0；
- 完整2000步primary/total分别与式(112)、式(112)+(113)原始分项逐点完全一致。

第三列mu在原文件中按反向能量顺序存储，参考拟合脚本也使用反转读取；本轮未把它当成读表错误。
还存在一个输入不完整点：独立表第443组（中心230.733 MeV）sigma=0.00231366而mu=0。
沿用参考约定，缺失分布的源列不生成粒子；活动列质量闭合不涵盖这一列。
该组占初始束流质量约15.80%，按源强加权占初始源率约17.27%。
将其mu单独替换成第442组的0.195326467 MeV并完整重跑后，
归一化曲线逐点最大变化只有0.002553个百分点，峰区secondary原始高度改变0.000962。
这说明该表格缺口不是本轮约2个百分点曲线差异的主因；该替换仅为诊断，
没有作为正式物理拟合或修复。

## 为什么primary仍然差5.645671个百分点

目标PDF的water230 primary采用去除catastrophic-loss计分的定义，用户指定式(112)
则包含该项。在相同状态下，原式(112)与红线最大差5.645671个百分点；
去除loss的诊断定义最大差1.938804个百分点。该诊断用于解释差异，不作为本轮正式计分。
在5 cm处，原始连续计分约4.26537，loss项约1.47553，产生了可见的前段平台抬高。
因此不能把全部5.65个百分点归因于源项或归一化，更不能通过调整secondary表消除primary差异。

参考仓库的Figure9指南还使用Ng1000拟合Q1核和primary T scale表；后者为1..1.498547，
与本轮S=T=1条件不同。本轮仅使用已发布的独立source表，没有再拟合红线。
目标红线所引用的完整sources.json在工作区缺失，目前无法证明其输入版本与本轮完全一致。
目标PDF图下注明“230 MeV NEW-BFPn Primary 仅在剂量输出中去掉 Eσc,tψ；
Total 保持原输出”，但未写明该Total正是式(112)+(113)。
因此红线primary与本轮式(112)的定义差异有直接文献依据，
total仍存在来源不明的计分和输入版本问题。

原始材料total沿0.02..40 cm积分分别为261.474945、250.493133、250.570136，
均高于230 MeV。式(112)把primary灾变移除能量纳入计分，secondary又沉积所转移能量，
该物理账本仍需核查；本轮没有擅自从指定公式扣除源能量。
这些积分排除入口小段且未包含完整边界账本，不能作为严格守恒验收。

## 输出与复核

- `source_rewrite_comparison.pdf/png`：三组原输入加一个单点敏感性诊断的计分、误差及原始secondary对照。
- `source_rewrite_metrics.csv`、`source_rewrite_validation.json`：指标、哈希和原始积分。
- `source_table_edge_audit.json`：缺失列在离散初始能谱中的权重；不能直接解释为全深度剂量影响。
- `../eq112_113_weak_reference_secondary/comparison.pdf/png`：最新运行与目标、FLUKA的两联图。
- `../eq112_113_weak_reference_secondary/dose_eq112_113.csv`：原始primary、secondary、total及归一化曲线。

误差在PDF矢量折线顶点上统计，并非连续误差上界。所有曲线均未平移深度或拟合幅值。

在new-bfpn根目录校验固定基线和刷新跨运行对照图：

```bash
verification/figure9/venv/bin/python verification/figure9/verify_baseline.py
verification/figure9/venv/bin/python verification/figure9/compare_source_rewrite.py
```

新结果用 `score_eq112_113.py --run` 指定新运行，并用 `--output` 指定新的导出目录；
该脚本不会覆盖已锁定的基线目录。
