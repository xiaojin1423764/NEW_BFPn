# 完整算法文档与当前源码审计（2026-11-28）

> 最新进展：严格使用式 (112)+(113) 的结果见 `eq112_113_*`。独立 source 表的完整对照
> 将 total 最大差从 3.734438 pp 降到 1.861473 pp，primary 完全不变。旧 `eq61`
> 仅补输入斜率的尝试已被取代：相邻输出行差分不是输入斜率投影，旧核还排除同格转移。
> 正确弱投影现已集成，开关 `--projected-source-weak-form`；默认仍保留旧路径以作对照。
> 详见 [受控核查报告](controlled_audit/README.md)。下文保留最初审计记录及其适用时点。

后续固定 Nx2000、横向14×14、Ng500、角11×11 的 water230 受控核查见
[controlled_audit/README.md](controlled_audit/README.md)。该核查新增原始能量账本、
式 (61) 输入斜率源的独立 GPU 测试与修复，以及 SIPG/初始投影/独立源表对照。
下面保留较早窄域诊断的原始结论和限制，数值不代表最新网格。

对照文档：`../../algorithm_for_projected_boltzmann_full.pdf`。
目标红线仍为 `../../original_pdf_page18_figure9_plus_new_bfpn_no_scale.pdf` 第一页。

## 核心结论

除以自身峰值的代码正确。上次 16–19 pp 的 primary 差异很大一部分来自横向域/边界条件的不同，不能作为完整算法本身存在同等大小误差的证据。原重算配置为 Ly=Lz=1 cm、零入流出流边界，而文档第 41 页及 BFPn_GPU 的 FLUKA 输入明确使用 [-4,4] cm，即 8×8 cm 横向区域。窄域会在长射程处丢失粒子、压低峰值，峰归一化再把入口/平台相对抬高。

水 230 MeV 的实算：

| 条件 | primary 入口/自身峰值 | 相对目标 primary 矢量顶点最大差 |
|---|---:|---:|
| 原 1×1 cm 横向域 | 0.4020 | 16.883 pp |
| 关闭横向输运，诊断 | 0.2162 | 5.021 pp |
| 8×8 cm 横向域，Ny=Nz=10 | 0.2173 | 4.838 pp |
| PDF 目标 | 约 0.2373 | — |

宽域和关闭横向输运的 primary 归一化曲线在完整 2000 节点上最大只差 0.233 pp。骨 230 MeV 的关闭横向输运诊断把入口/峰值从 0.4282 降到 0.2216，目标约 0.2404；最大差从 18.779 降到 5.054 pp。

限制：宽域试算保持 Ny=Nz=10，因此 dy=dz 从 0.1 cm 改为 0.8 cm；它是域敏感性检查，尚非横向网格收敛结果。关闭横向输运改变了方程，只能作为齐次介质积分量的诊断，不能代替原模型验收。关闭输运时使用 Ny=Nz=2：在齐次介质、无横向耦合、所有局部算子正齐次的条件下，初始横向高斯只作为固定权重因子，峰归一化后这一因子消去。宽域保留原 Ny=Nz=10 的独立结果与该诊断接近，支持边界流失的解释。

算法文档第 39 页的未归一化图自身也有 230 MeV 前段隆起。文档中该图与目标 Figure 9 红线并非相同形状；不能先假定两者一定对应同一输入、计算域和计分定义。

## 归一化核查

`compare.py:19` 对每条曲线截负后只执行 `D / max(D)`，原始 total 在求解器内求和后才归一化，没有把分别归一化的 primary/secondary 再相加。

水 230 MeV 原 primary 与目标的归一化值之比在 0.02、5、20、30 cm 分别约 1.694、1.687、1.391、1.106，不能用单个常数修复。峰位位于 32.5 cm，未发现把远端噪声当成最大值的情况。统一的初始束流质量因子也会在峰归一化中抵消；初始质量归一化开关不等于修复边界流失。

## 已确认的计分定义差异

文档第 35 页第一种材料剂量 I 是 primary 和 secondary 各自使用 stopping、straggling、catastrophic loss 的同一个 DG 算子，再对未归一化结果求和；散射源不直接积分。

上次 `run_cases.py` 为匹配旧日志，使用 `--secondary-eq24-formula --total-primary-exclude-loss`，且 230 MeV 加 `--primary-dose-exclude-loss`。参数名称中的 eq24 容易误导：在该源码中它是实验性源能量泛函。对同一水 230 MeV 状态逐项实测得到

```
previous_total = primary_material + secondary_material - source_energy
```

400 个每隔 5 步的采样点上，等式最大绝对残差为 3.28e-17。因此之前 total 对应文档第三种（含源能量的诊断），230 MeV 单独 primary 对应第五种 continuous primary；它们并非第一种材料 IDD 的 primary/total 配对。第一种路径可以通过现有开关组合计算，不能说代码完全没有实现它。

原始分项在 `audit-water230/dose_components_audit.csv`。源能量列是程序保存的端点中心源的能量矩，用于核对当前程序账本，并未声称它等于步末重新构造的瞬时源。分项审计源码单独复制在 `audit-source/`，可执行文件在 `build-audit/`；它输出的原有 primary/total 与原运行逐字节数值相同（最大绝对差均为 0）。为了隔离真正的 stopping，该诊断副本仅在 include_t_terms=false 时提前返回能量算子，原状态推进始终 include_t_terms=true，故未改动推进路径。

## 源码与文档的具体缺口

1. **源投影未完整实现文档式 (61)。** 当前严格 `streamingSecondarySourceTiledEnergyCenteredQ1Kernel`（bfpm_solver.cu:2053）只读取 primary 的常数模态，根本没有斜率模态和 ker_e2 参数。文档式 (61) 的 Q1 含输入斜率项 `K_E2 * psi_p^2 / 3`。令输出 Q2=0 不代表输入斜率对 Q1 的贡献也为零。legacy 分支存在模态混合，但不能据此宣称严格生产分支符合式 (61)。该问题影响 secondary，不能解释解耦 primary 的全部差异。

2. **关闭 T 或令 T=0 时，非加权 SIPG penalty 仍不为零。** bfpm_solver.cu:981–986 的非加权分支不乘 T，也不受 include_t_terms 开关控制。直接提取当前 `applyStrictEnergyOperator` 到 CPU 编译验证：S=T=sigma=0、内点单元 cur=(1,0)、相邻单元零、dE=rho=1 时，include_t_terms=false/true 均返回 LE=(-2,0)，而非零算子。T 加权 penalty 返回 (0,0)。这证实 `--strict-dose-no-t` 并不完全关闭这一离散项，也说明原默认 literal penalty 不满足 T→0 的物理退化检查。见 `energy_zero_coefficient_probe.cpp` 和 `.txt`。不能把这次单元算子反例直接量化为现有曲线的误差来源；同状态分项中 primary 连续剂量与 true stopping 最大只差 6.245e-7 solver units，约原 primary 峰值的 0.014 pp，所以它不是此次大平台差的充分解释。文档 §13.1 本身推荐 T 加权形式，调整生产路径前应补充 CPU/DG 对照及网格收敛。

3. **横向输运没有自动 CFL 验收和子循环。** spatial_transport.cu:325 直接执行一次 predictor/corrector，没有文档式 (75)–(76) 的最大 CFL 计算与 Nsub 循环。当前窄域条件的最大半步 CFL 约 0.0833，未违反通常的限制，因此这个缺口不是本次差异的直接证据，但更细横向网格/大角域会触发风险。

4. **主求解器未消费 PCG 失败状态。** angle_diffusion.cu 有 `convergenceStatus()`，GPU 测试会调用，但当前生产 bfpm_solver.cu 的调用链只检查 CUDA launch/同步错误，没有检查最大迭代/失效标志，也不记录真实 CN 残差与平均迭代数。测试通过说明测试配置可用，不代表每个生产角平面均已验收。当前尚无证据表明这次运行 PCG 实际失败。

5. **文档中“已实现”的谱法未包含在提供的源码。** 第 30–31 页写明 `BFPN_ANGLE_METHOD=pcg|spectral`、cuSOLVER 特征分解和 cuBLAS 变换已实现，但当前可见 angle_diffusion.cu/.cuh 只有 Jacobi-PCG，无该环境变量或谱法分支。这是交付源码/文档版本不一致，主要影响功能和性能，不应归因为此次 primary 剂量差。

6. **完整投影的流式路径和全局能量闭合验收尚不完整。** overlay 显式拒绝 streaming/lite/legacy，不能用这些路径支撑文档 §9 的完整模型大网格能力。full-memory 路径的 `--save-energy-components` / `--save-energy-flux` 未实际写出对应分项账本；这些输出集中在 streaming 分支，而该分支在完整投影中被拒绝。文档式 (127) 还需要入口/出口、横向边界、沉积及未追踪能量统一闭合；核的归一化审计不是这一全局闭合量。本次为此才加入独立诊断副本，不能用漂亮的归一化图代替闭合验收。

## 已有结构无需重复推倒

当前可见实现已具备：完整 Q1/2×2 Gauss 角度度量、Jacobi-PCG/CN、逐角点 sqrt(q) 能量因子、源输入 q^-1 权重（当前严格常数模态路径）、IDD q^-3/2 雅可比、P1-DG 能量矩 dE²/6、两个能量半步各自的端点中心源及 Strang 次序。源的 max 操作分别作用于两个端点再平均，这一点符合文档。当前完整 DG 边界残量直接进入剂量，没有看到在该 full-memory 路径上又额外加一遍 Pcutoff，因此不应无证据认定低能截断能量重复计分。

## 下一步顺序

先统一横向积分范围与物理计分定义，固定各模态和原始剂量输出；再补源式 (61)、零 T 退化和生产 PCG/CFL 验收；随后做横向域/空间网格与深度/能量网格收敛及总能量闭合。剩余约 5 pp 并未在本次查明全部原因，不能通过任意调峰值、幅度或射程宣布解决。

## 查看与复算

- `algorithm_audit.png` / `.pdf`：窄域、宽域、关闭输运及同状态计分对比。
- `algorithm_audit_metrics.csv`、`algorithm_audit_summary.json`：数值与审计残差。
- 各 `audit-*/command.json` / `run.log`：实际试算配置。
- `analyze_algorithm_audit.py`：读取现有审计产物重新生成图表。
- `energy_zero_coefficient_probe.cpp` / `.txt`：直接从当前源码抽取的零系数反例。

本次没有修改生产求解器的物理公式。CMake 增加可指定 SOURCE 的入口，便于编译独立诊断副本；所有试算结果与原 runs/ 分开保存。
