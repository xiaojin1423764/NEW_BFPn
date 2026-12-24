# Water230 2000/1000/11/20×20 数值异常定位

## 结论与证据范围

在本次实际使用的优化版 PCG 中发现了共享内存读写竞争，能够独立复现与完整算例同数量级的异常大数。
根本问题是程序同步，不是需要重新拟合 S、T 或 sigma。
完整算例修复后的复算已经完成并通过验证，原有数值爆炸没有重现。

原始失败结果保留在 `results/water230-nx2000-ng1000-angle11-yz20/`。
原始二进制和原始源码没有覆盖。

## 原始异常

- 1481 步，29.62 cm：次级剂量约 1.507，总剂量约 10.134。
- 1482 步，29.64 cm：次级剂量突然升至约 1.621e150。
- 后续次级剂量最大为 2.3984366539e155；主粒子剂量仍为通常量级。
- 运行完成了 2000 步，但两个 PCG 审计实例各记录一次有效右端的 breakdown。
- 原始二进制 SHA256：`d773510fdd4d097d8f42fc356b8a73113e8f5781c6ffcfbb85fc568a261a0100`。

## 缺陷位置与机制

原始文件：
`eq112_113_weak_reference_secondary/water230_pcg_psi_order/source/src/angle_diffusion.cu`

第 336–337 行：

```cpp
double2 initial=pairSum(make_double2(rr,rz),sums);
double bnorm=blockSum(bb,sums);
```

`pairSum` 在第 297 行的同步之后才读取 `scratch[0]` 和 `scratch[1]`。
第二次归约 `blockSum` 在第 64 行让每个 warp 的 lane 0 写入 `sums[warp]`。
因此，warp 1 可以在 warp 0 读取前覆盖 `sums[1]`。
PCG 的初始 `rho=initial.y` 就可能读到另一种范数的局部和，破坏后续迭代。

前一个同步只保证归约结果写完，不能保证所有读者已读完后才开始复用该内存。
修正是在两个调用之间加入一个 `__syncthreads()`，保持矩阵、右端项、容差和迭代算法不变。

## 最小复现

测试代码：`test_pcg_shared_scratch.cu`。
自动编译和验证：`audit_pcg_scratch_race.py`。

采用实际 11×11 角度矩阵、32 个空间平面、双精度与原 PCG 容差。
为稳定复现合法但不利的线程执行顺序，调度测试在 `pairSum` 末尾给 warp 0 增加 10 微秒延迟。
延迟不改变矩阵或输入；它用于证明竞争可以造成错误，不是对原始运行调度的录制重放。

| 检查 | 原版 | 加同步版 |
|---|---:|---:|
| CUDA racecheck | 1 类错误，512 次冲突 | 0 冲突 |
| 普通调度最大真实相对残差 | 1.0022e-11 | 1.0022e-11 |
| 不利合法调度的最大输出绝对值 | 9.4563e155 | 1.183686 |
| 不利合法调度的最大真实相对残差 | inf | 1.0022e-11 |

大数本身仍可以是有限 double，但残差平方会溢出。这解释了为何仅检查 `isfinite` 不足，
以及原日志可同时出现有效 breakdown 和较小的“最大有限相对残差”：原审计没有把非有限相对残差计入该最大值。

结果在 `results/water230-instability-audit/pcg_race_summary.json` 和相邻日志中。

```bash
python3 verification/figure9/audit_pcg_scratch_race.py \
  --output verification/figure9/results/water230-instability-audit \
  --sanitizer .tools/cuda-sanitizer/usr/local/cuda-12.8/compute-sanitizer/compute-sanitizer
```

## 完整求解器检查与复算

缩小横向窗口至 0.8×0.8 cm、2×2 区间（仍保持 dy=dz=0.4 cm）后，原程序运行 2000 步没有爆炸。
这说明缺陷不一定每次触发；该小窗口试验不是原始物理问题的有效替代解。

修复版在原完整网格上的 10 步检查通过：所有剂量分项相对原版短程检查逐字节数值相同，
能量表插值、能量矩、剂量恒等式及 PCG 审计通过。
见 `results/water230-instability-audit/fixed-smoke10/`。

完整复算输出：`results/water230-nx2000-ng1000-angle11-yz20-pcg-barrier/`。
运行脚本 `run_water230_pcg_barrier_fix.py` 验证全部原始材料文件及源码哈希，
只允许上述一个同步补丁。原参数、FLUKA S、旧 T、源项、2000/1000/11/20×20 网格均保持原样。
该目录的 `status.json` 为实际完成状态；只有所有验证通过后才生成有效误差结果。

## 完整复算结果

- 2000 步完成，包含后处理用时 2332.956 秒（38 分 53 秒）。
- 两个 PCG 实例的 breakdown、最大迭代失败、残差超过 1e-9 的次数均为零；最大真实相对残差约 1e-10。
- 29.62、29.64、29.66 cm 的次级剂量依次为 1.507037、1.511997、1.517003，平滑通过原失稳位置。
- 次级剂量最大 2.718915，没有巨大数值；主粒子连续剂量与失败运行的结果完全一致。
- 总剂量共同 500 点 MAE/RMSE：0.795364 / 0.970509 个百分点。
- 总剂量原生 2000 点 MAE/RMSE：0.799217 / 0.975147 个百分点。
- 第 7 页原 Nx2000/Ng500/yz14 基线共同 500 点为 0.738506 / 0.916211。
  本次同时改变能群和横向网格，误差略增不能归因于其中单一因素。
- 单独次级分量的形状差异仍明显，原生 2000 点 MAE/RMSE 为 50.824935 / 58.911623 个百分点；
  总剂量接近不意味着主、次级分量分别对齐了 FLUKA。

本次已证实同步修复消除了这一完整算例的异常，未改变物理系数或重新拟合模型。

