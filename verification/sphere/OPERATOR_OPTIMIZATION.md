# 球体算子性能检查（2026-12-09）

旧长任务已停止，部分结果保留在 `results/water100-nx4000-angle13-ng1000/`。
优化使用独立构建，原来的 `build-cuda` 二进制和材料数据未覆盖。

## 配置和工具

- RTX 5080，CUDA 12.8，double precision。
- 水，100 MeV，球半径 20 cm，径向入射；Nx=4000，Ny=Nz=24，Ng=1000，u/v 各 13 个内点。
- 测试只缩短终止深度；Lx=40 cm、ds=0.01 cm 及全部其他网格保持不变。
- Nsight Systems 2025.1.3、Nsight Compute 2025.1.1，本地工具在 `.tools/nsight/`。
- ncu 普通用户遇到 `ERR_NVGPUCTRPERM`，随后使用现有免密 sudo 完成采样；未修改驱动的权限配置。

## 发现与修改

`results/operator-optimization/nsys-baseline/stats.txt` 显示，原版 6 步中：

| 核函数 | GPU 核函数累计时间占比 | 单次平均时间 |
|---|---:|---:|
| 源项能量卷积 | 60.9% | 1005 ms |
| 严格能量剂量积分 | 16.0% | 52.7 ms |
| 源项角度卷积 | 1.8% | 30.0 ms |
| 能量 CN 求解 | 1.6% | 13.5 ms |

原能量卷积的 ncu 采样中计算吞吐率为 89.92%，DRAM 吞吐率为 25.49%。
通用双精度 `/3` 位于最内层，单次卷积约执行 184 亿次；直接增加访存复用没有解决主要瓶颈。

最终修改：

1. 常数除以 3 使用倒数乘法与 FMA 残差校正。极小数、非有限数仍走原除法，零保留符号。
   显式维持原来的乘法、FMA 和加法舍入顺序；没有使用 fast-math 或单精度。
2. 每线程处理 16 个相邻输出能群，共用原有 64 能群 union CSR 输入列表；保留每个输出的输入累加顺序，
   只跳过原 CSR 已排除的零系数。
3. 同一次剂量诊断中相同状态、相同参数的重复积分直接复用标量结果。缓存不跨时间步，所有输出列仍计算并保存。

共享内存角度卷积试验没有带来整体收益，未纳入最终构建。
S(E)、T(E)、sigma、核函数拟合、角度离散、球面吸收、分裂顺序和计分定义均保持不变。
原来的 36 个角核非有限采样警告也未在性能修改中处理，详见旧任务的 `radial/AUDIT_NOTES.md`。

## 已有验证

6 步对照：原版 3.293559 s/步，优化试验版 1.733629 s/步，约 1.90 倍加速。
IDD、能量矩、剂量分项审计及材料/核函数审计文件逐字节相同；球面剂量平面受 atomicAdd 顺序影响，
最大绝对差约 2.88e-13。

单算子测试包括 5000 万个不同指数/符号的 binary64 输入、极小数和有符号零；
以及 Ng=31/1000、角度 5/13/21、正负 DG 输入、空 CSR 行、零系数、尾块、两种 dg 约定。
测试直接比较原核与新核，要求逐位相同。

最终独立构建 `build-optimized-v1` 的 **20 步**对照：

| 项目 | 原版 | 优化版 |
|---|---:|---:|
| 每步总耗时 | 3.290878 s | 1.733509 s |
| 每步 energy 阶段 | 2.140395 s | 0.745456 s |
| 每步 diagnostics 阶段 | 0.565128 s | 0.403499 s |

整体加速 **1.898 倍**。主/次级 IDD、能量矩、剂量分项及材料审计逐字节相同。
两个角能量矩文件在约 1e-16 的守恒残差上存在最大 4.93e-32 的 atomicAdd 舍入差；
球面剂量平面最大绝对差 4.76e-13，按 `max(1, |reference|)` 缩放后最大 5.69e-14。
PCG 没有超过 1e-9 的审计残差或有效右端项的收敛失败。

最终 nsys 显示源项能量卷积每次由 **1005 ms 降到 305 ms**；
6 步内相同剂量泛函的核调用数由 **60 降到 42**。
相同 ncu 采样设置下，该核由 1.22 s 降到 370.49 ms；优化核仍受计算吞吐限制，
寄存器使用为 72/线程，没有新增完整相空间数组。
最终构建 SHA256 为 `7db8c28b451b25436031a491c7e425fb5b6abb7852b86c6f438e3763509b5d71`。

结果与 profiler 报告保存在 `results/operator-optimization/`：

- `final-comparison.json`：20 步全部输出的逐文件核查。
- `final-kernel-tests.jsonl`：5000 万除法输入及 24 个卷积测试，全部逐位一致。
- `nsys-baseline/trace.nsys-rep`、`nsys-optimized/trace.nsys-rep` 和各自 `stats.txt`。
- `ncu-baseline-root/kernel.ncu-rep`、`ncu-optimized/kernel.ncu-rep`。

性能数字只表示相应短程工作负载；完整深度的耗时还会随解的分布变化。

原配置的 4000 步径向计算已使用最终二进制从头重启于
`results/water100-nx4000-angle13-ng1000-optimized/`。
`job_manifest.json` 和 `radial/run_manifest.json` 记录实际状态；完成后驱动自动做 AB 映射、
保存 FLUKA 对比指标及 `radial/sphere_vs_fluka.pdf`。

## 复现

```bash
python3 verification/sphere/build_sphere.py --output verification/sphere/build-optimized-v1 --optimize-source
/usr/local/cuda/bin/nvcc -O3 -arch=sm_120 -Iverification/sphere/build-optimized-v1/source/src verification/sphere/test_source_kernels.cu -o verification/sphere/build-optimized-v1/build/test_source_kernels
verification/sphere/build-optimized-v1/build/test_source_kernels
python3 verification/sphere/profile_operators.py --binary verification/sphere/build-optimized-v1/build/bfp_full_metric_solver --output /tmp/sphere-profile-check --steps 20
```

输出目录必须是新目录。`profile_operators.py --profiler nsys|ncu --tool <工具路径>` 可生成报告，
`--privileged-profiler` 仅用于需要管理员计数器权限的 ncu。

优化构建可设置 `BFPN_SOURCE_REFERENCE=1` 选回原能量源项，或 `BFPN_SOURCE_FLAT=1` 检查非分块优化核。
诊断缓存仍生效；完整原版性能基准应使用原 `build-cuda` 二进制。
