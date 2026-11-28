# Water230：源码、计分与输入的受控核查

本目录只检查 water 230 MeV，不计算 bone。正式对照沿用用户最后指定的
Nx=2000、Ny=Nz=14、Ng=500、11×11 角点；横向域 8×8 cm，角域 [-1,1]²。
S=T=1，关闭经验骨材料修正、截面标定和空间裁零。

`comparison.pdf/png` 比较完整计算；`metrics.csv` 只收录完成的运行。
比较脚本现统一使用 primary 式 (112)、total 式 (112)+(113)。
每次运行的独立正式导出另见相邻 `eq112_113_*` 目录。旧版图曾采用 continuous primary，
该旧定义不再作为正式输出。
每条曲线截负后除以自己的峰值，不移动深度，不拟合幅值或射程。
PDF 误差在提取的矢量折线顶点上、共同深度区间内统计，不是连续曲线误差上界。

## 需要优先处理的物理账本问题

最新用户网格的未归一化结果，按水的单位密度沿 x=0.02..40 cm 梯形积分：

| 分量 | MeV / 归一化入射质子 |
|---|---:|
| primary 材料计分 | 227.899624 |
| primary 连续损失计分 | 192.877401 |
| secondary 材料计分 | 33.575321 |
| 材料 total | **261.474945** |
| 保存的 secondary 源能量矩 | 33.947593 |
| 材料 total − 源能量矩 | **227.527352** |
| 注入动能 | **230** |

初始离散质量归一为 1，初始束流位于 u=v=0，能谱中心 230 MeV。
材料 total 已超过入射动能约 13.7%。若 catastrophic loss 的全能量移除同时作为
primary 沉积，且转移给被追踪 secondary 的能量随后又沉积，便会重复计入这部分能量。
文档式 (112)–(113) 确实要求该材料计分，因此这是文档物理解释/账本闭合需要核实的问题，
不能仅以代码逐项照写公式就宣布物理总剂量正确。

上述积分排除了第一小段 [0,0.02] cm；源列为保存的半步端点中心源，
不是步末重新构造的瞬时源。这里没有恢复全部横向、角边界及低能流出账本，
所以 227.527352 MeV 接近 230 MeV 也不能作为完整守恒验收通过。
`energy_ledger.json` 和 `energy_ledger.pdf/png` 保存数值及累计曲线。

## 受控对照的定义

- `weighted`：只改变 SIPG penalty 为 T 加权形式。因为原 CLI 的 `--paper-strict`
  会强制覆盖 T 加权开关，使用 `--secondary-source-q1-only` 保留相同源路径，
  并继续显式关闭经验修正。该变化使 primary 的 PDF 最大差从 1.938804 pp
  变为 2.133842 pp，total 从 3.734438 pp 变为 3.753856 pp，**不是本次差异主因**。
- `projected`：只把初始高斯能谱做四点 Gauss 的 DG L2 投影，保留输入斜率。
- `eq61`：已废弃的中间诊断，只补输入斜率，尚未修复能量核构造；相关运行已停止。原严格中心源只读取 primary 均值，
  把输出 Q2=0 误用为可以丢弃输入斜率；修复后 Q1 含 `K_E2*f/3`。
  两端点的均值分别截负后平均，斜率带符号平均，两个模态均含输入角 q^-1 权。
  同时为每个能量半步分配并保存斜率端点快照；Q2 仍为零。
- `reference_secondary`：只换用 BFPn_GPU 复现指南已发布的独立 secondary/source 表：
  `results/fluka_sigma_refit/water_230_a4_protons_eventid_fit_20260903/secondary_source`。
  primary/loss 及 secondary loss 表不变，未使用其 primary T 拟合表或 Ng1000 Q1 拟合核。
  这不是重新拟合当前红线，也不声称该表就是目标红线实际使用的输入。

独立 source 表与当前共享 primary/loss 表的差异实在存在：50 MeV 的源强约为
0.005758 vs 0.015884 cm^-1，230 MeV 约为 0.002411 vs 0.003254 cm^-1。
把灾变移除率等同于被追踪 secondary 的产生率需要独立的物理依据。

另有 `energy500_notransport` / `energy1000_notransport`，专用于齐次、无横向输运的
Ng 敏感性检查。保留完整角度/能量/源算子，横向初始因子在峰归一化中抵消。
它们是改变了模型的诊断，**不是 14×14 用户网格的正式结果或其收敛证明**。
两者完成后 `energy_grid_diagnostic.json` 给出 Ng 间差异；不混入正式比较图。

## 与参考仓库基线的区别

`BFPn_GPU/docs/reproducibility_20261108_zh.md` 的 Figure9 基线使用独立源表、
Ng1000 拟合 Q1 核和 primary straggling scale 表，且警告不要额外加入 paper-strict
或初始 DG 投影。该 T scale 表范围为 1..1.498547，不能把它与目标 PDF 标注的
S=T=1 不加区分地混用。目标红线引用的
`angle21_fluka_pic_20261118/angle11_vs21_fluka_pic_metrics.csv` 及 `sources.json`
在当前工作区仍缺失，故尚不能校验目标的完整输入与源码版本。

## 修复与复算

生产补丁在 `docs/projected_boltzmann/solver/cuda/patch_integrated_sources.cmake`，
新源核在同目录 `projected_source.cuh`，无需修改 BFPn_GPU 参考仓库。
`test_projected_source.cu` 在 GPU 上核对独立二点 Gauss 积分，覆盖带符号斜率、
端点分别截负、非平凡角度权、多个空间点、末尾不完整 tile，以及零斜率退化。
最大差 2.22e-16，见 `source_test.txt`。这验证模态代数，不能替代 FLUKA 源表的物理验证。

`eq61-source` 是保留原逐项诊断输出的独立副本；`prepare_eq61_audit.py`
从 paper-source 构造它。编译必须与 baseline 一样使用 Release。
`eq61/debug_attempt` 是已终止的无优化试算，不参与比较。
各运行的 run_manifest.json 保存实际命令、输入和源码/二进制哈希。

在 new-bfpn 根目录执行：

```bash
verification/figure9/build-paper/test_projected_source
verification/figure9/venv/bin/python verification/figure9/run_controlled_audit.py weighted
verification/figure9/venv/bin/python verification/figure9/run_controlled_audit.py projected
verification/figure9/venv/bin/python verification/figure9/prepare_eq61_audit.py
cmake -S verification/figure9 -B verification/figure9/build-eq61 -DCMAKE_BUILD_TYPE=Release -DSOURCE="$PWD/verification/figure9/eq61-source"
cmake --build verification/figure9/build-eq61 --target bfp_full_metric_solver -j4
verification/figure9/venv/bin/python verification/figure9/run_controlled_audit.py eq61
verification/figure9/venv/bin/python verification/figure9/run_controlled_audit.py reference_secondary
verification/figure9/venv/bin/python verification/figure9/analyze_controlled_audit.py
```

准备脚本拒绝覆盖已有 eq61-source；已有副本时从编译步骤继续。


## 最新源项重写（取代旧 eq61 尝试）

`weak_reference_secondary` 使用 `--projected-source-weak-form`：
对输入格做 Gauss 弱投影，对输出格解析积分指数分布，允许同格转移；
斜率核由输入坐标投影得到，不再用相邻输出行差分。输出 Q2 仍按文档取零。
第三列 mu 的文件顺序按参考拟合脚本约定反转，不能视为文件读错。
`projected_source_energy.hpp` 与 `patch_weak_source.cmake` 是正式实现；默认路径保持原样。

GPU 模态积分最大误差 2.22e-16；CPU 源核测试覆盖列质量、斜率零和及零能损极限。
完整网格两步测试：默认路径与冻结基线 total 最大差为 0；新核列质量残差
1.39e-16、斜率列和残差 2.02e-17，见 `weak_smoke_validation.json`。

已完成的 `reference_secondary` 单变量对照将 total 对红线最大差从 3.734438 pp
降至 1.861473 pp，primary 输出哈希完全一致。该表来自参考仓库已发布输入，
不是为当前红线新拟合的参数；目标红线确切来源清单仍缺失。

独立能量诊断见 `../independent_energy_reference.py` 和对应输出目录：
Chang–Cooper 有限体积参考不复用 DG 代数；Ng500/1000/2000 的 GPU 齐次能量
曲线相对最细参考的归一化最大差约 1.858/0.549/0.431 pp。
细网格 GPU 的截面重采样与参考的分段常数截面略有不同，不能把残差完全归于 DG。
这些结果支持能量推进总体收敛，并不证明用户 Ng500 已充分收敛。


## 新弱投影的完整计算结果

`weak_reference_secondary` 已完成2000步，耗时585.54秒。total最大差2.019893 pp，
RMSE 0.921044 pp，R80误差-0.106118 mm；相对原核配独立表（1.861473/0.967323 pp），
峰区和RMSE改善，最大差略增，不能据此宣称已复现目标。primary逐字节不变。

完整图、三组对照和剩余问题见 [最新结果报告](../fixed_score_investigation/README.md)。
正式式(112)+(113)单次导出见 `../eq112_113_weak_reference_secondary/`。
该源表仍有第443组sigma>0而mu=0的缺失拟合点，活动列闭合不覆盖此列。
单独以邻组mu补该点并完整重算后，total最大差2.019550 pp，
相对原表的归一化曲线逐点最大变化0.002553 pp，说明该缺口不是当前主因。
