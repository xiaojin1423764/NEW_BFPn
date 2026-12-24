# 长方体方程实现核查（2026-12-10）

本次对照 `docs/projected_boltzmann/pdf/algorithm_for_projected_boltzmann_full.pdf`
及对应 TeX，核查完整投影方程的长方体 primary/secondary 路径。
发现并修复了实现问题；修复后的独立测试通过。这个结论针对下述新构建及所列配置，
不表示历史二进制自动更新，也不表示已经证明与 FLUKA 一致或全部网格收敛。

## 使用哪一份实现

- 冻结起点：`eq112_113_weak_reference_secondary/water230_pcg_psi_order/source/`。
- 新源码：`build-cuboid-audit-complete-20261210/source/`。
- 已编译程序：`build-cuboid-audit-complete-20261210/build/bfp_full_metric_solver`。
- 修改及文件 SHA-256：新构建目录的 `build_manifest.json`。
- 可复现构建入口：[prepare_audited_cuboid.py](prepare_audited_cuboid.py)。

必须启用 `--paper-strict --energy-model eq15 --eq15-straggling
--projected-source-weak-form`，使用完整内存路径。
`--no-spatial-clipping` 现在对两类粒子都生效。
采用 Eq.10.8/10.9 时，不能附加删除 loss、增减 source-energy 或替换 loss 能量的诊断选项。
primary/secondary 分别使用对应物理表；源表与 primary 移除表并非必然相同。

```bash
verification/figure9/venv/bin/python verification/figure9/prepare_audited_cuboid.py \
  --output verification/figure9/build-cuboid-audited-new
```

脚本在新目录复制并修补，不覆盖旧源码、二进制和结果。
已有运行参数可从锁定 `run_manifest.json` 读取，替换程序路径和输出目录；
不要直接使用本目录历史 `run_cases.py` 作为本次配置入口，它包含早期窄域和诊断计分选项。
本次未启动新的完整 2000 步长方体生产运行。

## 本次修复

| 问题 | 修复与影响 |
|---|---|
| 优化 PCG 的两次归约复用 shared scratch，前次读取未全部完成 | 加 block barrier；避免初始残差归约竞争。维护版 `angle_diffusion.cu` 也加了归约返回前的 barrier。此前已有独立修复实验，本次合入统一构建。 |
| 完整耦合路径只对 primary 传递 `--no-spatial-clipping` | 两次横向半步均对 secondary 传递该选项；DG 斜率始终保留符号。此前已有独立修复实验，本次合入。 |
| 源角核仍按旧逻辑遗漏最高输入能群 | 弱投影模式遍历全部输入群，并停止清空末行 CSR；重采样循环同步覆盖末群。合成正源核证明旧实现末行 inactive、新实现末行概率和为 1。真实输入缺失的数据不会因此自动补全。 |
| 文档要求的横向 CFL 子循环尚未落实 | 对显式 MUSCL–Heun 计算 `ceil(h max(|u|/dy+|v|/dz)/0.45)` 子步，外层 Strang 长度不变；稳定的小步不变。旧实验性的 CN 横向路径不使用此包装。 |

维护补丁同步到 `docs/projected_boltzmann/solver/cuda/patch_weak_source.cmake`
及 `patch_transport_cfl.cmake`。从外部 `BFPn_GPU` 原源码重新应用 overlay 后，
补丁锚点检查、完整编译、角度 GPU 测试和两个源投影测试均通过，
见 `build-cuboid-overlay-check-20261210/checks.json`。

## 按方程项核查

令 `q=1+u²+v²`。`psi` 是投影后的未知量，不可把物理角度权和输入源权混用。

| 方程部分 | 实现与检查 |
|---|---|
| `rho sqrt(q) d_E(S psi)` | 能量 P1-DG 上风弱式；面值和体积分均核对，低能面符号正确。`S` 面插值与 DG 模态质量矩一起使用。 |
| `rho sqrt(q)/2 d_E²(T psi)` | 展开为 `d_E(T d_E psi)+d_E(T' psi)`；SIPG 通量、对称项、penalty 和系数导数均核对。检查加权/非加权 penalty 及 zero-exterior/no-flux 两种边界。 |
| `-sigma_ct sqrt(q) psi` | 两个能量模态均有局部损失，乘一次 `sqrt(q)`。当前表为每长度截面，不能额外再乘一次密度。 |
| `-u d_y psi-v d_z psi` | 两类粒子、两个 DG 模态使用 MUSCL 上风面通量及两阶段 Heun；零横向入流；有符号模式与截负模式分别验证。加入 CFL 子循环。 |
| 完整度量角扩散 | 对 `chi=sqrt(q) psi` 使用 Q1 刚度及 `W=q^-2` 的 CN-PCG，系数含 `rho sigma_tr/2`。矩阵对称性、制造解收敛、GPU 角能量矩、PCG 真残差均通过。 |
| 灾变散射源 `C[psi_p]` | 输入角权为 `q(input)^-1 du dv`；不是 dose 的 `q^-3/2`。先处理输入角核，再做能量弱投影；仅 primary 产生一次散射 secondary 源。 |
| Strang 和端点源 | 每半步保存 primary 的两个模态，推进 primary 后分别求两端源，再平均并推进 secondary；随后 `T(h) A(dx) T(h)`，最后再做能量半步。含截负时仍分别计算端点，不能先平均再截负。 |
| 入射和积分 | 使用投影角权归一化，横向积分按配置使用梯形权；运行记录保留具体角域、空间域和束宽。初始束流与输运的有限角域/边界是模型配置的一部分。 |
| Eq.10.8/10.9 dose | 对对应粒子的同一个离散能量算子取负能量矩；`dE*(E_mid*op1+dE*op2/6)`，乘 `q^-3/2` 和空间角求积权，再除密度得到该程序的质量归一化 IDD。两式均保留 catastrophic loss；total 为两者相加。没有另行从 secondary 扣除源能量。 |

此前 [离轴能量推进核查](offaxis_energy_audit/README.md) 已独立验证生产能量路径的
角点局部缩放、缓存/非缓存及 GPU/CPU 直接解；本次提取的能量算子与已验证算子相同。

## 用户记得的源投影修正

此前修改的是**输入能量群内的弱投影**：对输入能量做 Gauss 积分，对允许的输出能量
区间做积分，允许同能群转移。原来的强制至少损失一格及“输出相邻行相减”不等价于输入投影。

Eq.5.3（文档旧标签 Eq.61）的结构是
`Q1 = dE sum(K_E1 K_angle psi_p1 + K_E2 K_angle psi_p2/3)`。
其中 `K_E2` 是输入局部 DG 坐标上的斜率投影，`1/3` 来自质量矩；primary 的斜率不能丢。
本次测试专门证明丢掉斜率会产生可检测差异，优化的分离 kernel 与融合参考逐值相同。

当前仍按文档 Remark 1 **令输出 `Q2=0`**。这不等于不使用输入 `psi_p2`。
它是已声明的输出源常数模态近似，不是任意源函数的完整双模态 L2 投影。
若要求解除这个近似，须另外实现输出 `Q2` 并做收敛验证。

## 数值证据

主测试：[audit_cuboid_equations.py](audit_cuboid_equations.py)，
结果 `results/cuboid-equation-complete-20261210/summary.json`。

复查时为 `--output` 指定尚不存在的新目录：

```bash
verification/figure9/venv/bin/python verification/figure9/audit_cuboid_equations.py \
  --build verification/figure9/build-cuboid-audit-complete-20261210 \
  --output verification/figure9/results/cuboid-equation-recheck
verification/figure9/venv/bin/python verification/figure9/audit_cuboid_transport.py \
  --build verification/figure9/build-cuboid-audit-complete-20261210 \
  --output verification/figure9/results/cuboid-transport-recheck
```

| 检查 | 结果 |
|---|---|
| S/T/loss 分别及联合的独立弱式，272 个单元配置 | 最大缩放误差 `2.2762e-15` |
| GPU dose 对独立弱式能量矩，16 种组合 | 最大缩放误差 `1.8463e-15` |
| 能量源质量/斜率质量残差 | `6.939e-18` / `1.301e-18` |
| GPU 源对独立 Gauss 积分 | 最大绝对误差 `2.220e-16` |
| 优化分离源对融合参考 | 最大差 `0` |
| 角 Q1 刚度对称性、制造解阶 | `3.553e-15`；`1.927 / 1.967` |
| GPU Eq.102a 角能量矩对 CPU | `5.551e-17` |
| 两组 8 步完整耦合运行，缓存开/关 | dose 各列最大差 `0`；PCG 最大真相对残差 `1.379e-14` |
| 最高输入群合成核 | 修复前角行概率和 `0`，修复后约 `1` |

补充检查：

- [audit_cuboid_transport.py](audit_cuboid_transport.py)：实际 CUDA 类对独立 NumPy 面通量，
  12 种组合（3 个 limiter、符号保留/截负、小步/8 个 CFL 子步），最大误差 `2.2204e-16`。
  9 个能量平面同时覆盖了 8 平面分块余数。结果 `results/cuboid-transport-cfl-20261210/summary.json`。
- 实际优化 PCG kernel 的 Compute Sanitizer racecheck：`0 errors, 0 warnings`，
  专用残差测试最大 `1.0023e-11`，无非有限值。
  记录 `results/cuboid-pcg-audit-20261210/racecheck.log`。
- 实际水 S 表的 Gauss/低能截断 dose 检查：最大缩放误差 `1.223e-13`；
  错误斜率符号和错误能量矩系数的反例均被拒绝。
  结果 `results/cuboid-equation-verified-20261210/dose/summary.json`。

能量算子 SHA-256：`cd02e65badc4c71fc8f8fe56bedb7381d4ab2d736fc808860d91e4f6293f36bb`。
dose kernel SHA-256：`a6a6016beb5de38ad2efeef51459e4a230e839393b8723560d08e2336570d5f4`。
二者未被本次修复改写。

## 结论的边界

1. 目前源表存在缺失/零参数。例如已记录的 Water230 原 500 群中第 443 群
   （约 230.733 MeV）有非零 source sigma、零能损尺度，无法生成有效源分布。
   代码核对通过不等于输入物理数据齐全。本次没有任意插补它。
2. 实际水材料和独立源文件都是 499 行三参数加 500 行截面；其重采样沿用旧表
   `source_groups=parameter_rows+1` 约定，拟合脚本也明确使用该约定。
   不能把任意新的无能量列文件直接当成此格式。最高群缺失参数在直接读取时仍缺失；
   修复的是跳过已有/重采样末群的代码，不是造出物理数据。
3. 输出 `Q2=0`、源能量/角度可分离及 P2 角核闭合、只保留一次灾变散射，都是模型近似。
   S/T/截面的物理精确性不能由本次代码测试证明。
4. Eq.10.8+10.9 是用户指定的材料移除能量计分；其与 FLUKA 局部沉积之间的能量转移定义
   仍须区分。不能为贴合 FLUKA 擅自删掉 `E sigma_ct psi`。
5. 本次的面通量守恒检查针对有限体积的无权离散和，不构成梯形横向诊断积分的精确守恒证明。
   角度、能量、空间、深度的联合收敛及完整曲线误差仍需生产运行验证。
6. 正在运行的球域任务使用启动时的二进制，本次长方体修复不会自动作用于该任务。
