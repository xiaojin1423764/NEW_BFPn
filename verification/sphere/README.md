# 球体区域与两种入射

旧长方体研究基线：`7e2915d`（`main`，已推送）。球体研究在
`feature/spherical-domain-incidence` 分支。旧水/骨基线源码和材料系数不变，
CUDA 采用独立生成目录，原始角度、能量和次级源算子继续复用。
已完成的运行、积分守恒与测试结果见 [验证记录](VALIDATION.md)。
当前 BFP–FLUKA 偏差的系数来源、计分口径及固定系数加密试验见
[差异核查](DISCREPANCY_AUDIT.md)。
Nsight 性能剖析、保持原方程的源项优化和独立构建方法见
[算子优化记录](OPERATOR_OPTIMIZATION.md)。

## 几何与坐标

长度沿用项目的 **cm**。半径 `R=20`，球心 `O=(0,0,0)`，
`A=(-R,0,0)`、`B=(R,0,0)`。大圆取 `Z=0`；各向同性、均匀材料下可整体旋转到任意大圆。

令 `alpha=10°`，`delta=0°`（指向圆心）或 `-5°`（图中在径向入射蓝线的上方）：

```text
C = (-R cos(alpha), R sin(alpha), 0)
e_s = (cos(alpha+delta), -sin(alpha+delta), 0)
e_y = (sin(alpha+delta),  cos(alpha+delta), 0)
e_z = (0, 0, 1)
r(s,y,z) = C + s e_s + y e_y + z e_z
AB 深度 = X + R
Omega_world = (e_s + u e_y + v e_z) / sqrt(1+u²+v²)
```

这里 `s` 是束流坐标，**不是 AB 深度**。旋转矩阵正交、行列式为 1，
无需添加球坐标的 `r² sin(theta)` 因子，也不改变原有投影角度度量。
局部球心为 `(R cos(delta), R sin(delta), 0)`，计算域为

```text
(s-R cos(delta))² + (y-R sin(delta))² + z² <= R²
```

计算推进到 `s_max=R(1+cos(delta))`，覆盖球体在束流方向的所有前向截面。
中心射线的真实离开位置为 `s_exit=2R cos(delta)`：径向 40 cm、斜入射
39.847787924 cm。斜入射离开后，其他散射射线仍可能在球内，因此不在
中心射线的离开位置直接截断整个计算。

当前默认源与长方体基线一致：横向高斯 `sigma_y=sigma_z=0.3 cm`，
沿 `e_s` 的极窄角高斯（sigma=1e-6，奇数角网格上只占中心节点），
能量高斯 `sigma_E=1 MeV`。默认入射能量仍为 230 MeV，可用 `--energy` 改动。
`--sigma-yz` 可调整横向标准差，`--point-source` 可恢复先前的点源。

高斯横向分布定义在经过 C、垂直于 `e_s` 的参考平面上。该平面在斜入射时
会切过球体：s=0 时已在球内的部分直接初始化，其余射线按各自与球面的交点
在对应深度注入，入球前不发生材料中的能损或散射。注入沿用长方体离散归一化
和原始能谱，不把球外尚未入射的束流永久清除，也不对已入射部分重新归一化。
CUDA 在横向半步端点注入，入射位置有半步量级的深度离散误差，需要随深度网格检验。
斜入射 s=0 前的上游输运不在此参考平面初值问题中。
CUDA 横向采用含中心节点的偶数区间数；CPU 有限体积采用奇数单元数。
当前 CUDA 和 CPU 入口默认取束流局部坐标 `y,z ∈ [-4,4] cm`，即
`--ly 8 --lz 8`；球半径仍为 20 cm，纵向推进范围不变。
实际计算域为球体与该横向窗口的交集，窗口外的散射贡献不再完整计算；
缩小窗口造成的 IDD 截断误差需通过加宽窗口对照评估。
可用 `--ly`、`--lz` 调整全宽；恢复完整球体包围盒时，径向入射取
`--ly 40 --lz 40`，默认 -5° 斜入射取 `--ly 43.4862297099 --lz 40`。
默认 `--tilt-deg -5`：相对 C→O 向上偏转 5°，入射方向位于蓝色径向线的上方。
`--tilt-deg 5` 可运行下方入射的对照。

## CUDA：完整 primary + secondary

在仓库根目录运行，依赖现有 CUDA 环境和水材料输入：

```bash
python3 verification/sphere/build_sphere.py
verification/figure9/venv/bin/python verification/sphere/run_sphere.py \
  --radius 20 --nx 2000 --ny 32 --nz 32 --angles 11 --ng 500 \
  --energy 100 --output verification/sphere/results/water100
verification/figure9/venv/bin/python verification/sphere/plot_sphere.py \
  verification/sphere/results/water100
```

首次构建生成 `verification/sphere/build-cuda-gaussian/source` 和二进制，支持高斯束与曲面入口；
旧 `build-cuda`、`build-cuda-yz4` 保留用于点源研究，不能用于新的默认高斯束。
重复构建时用 `--output` 指定新目录，以免覆盖已研究的源码。
`run_sphere.py --dry-run` 可检查两组命令和几何；
`--incidence radial|tilted` 可单独运行，`--primary-only` 可做初级对照。
默认 runner 采用已有 Water230 PCG 输入清单中的水材料、FLUKA 阻止本领表及
次级源表，默认保留 230 MeV 入射；上面的示例用 `--energy 100` 切换到 100 MeV。
这是水材料的几何研究入口，
并非新生成的 100 MeV FLUKA 基准。`--material bone` 使用已有 PBONE 输入表，
仍保持完整度量 PCG 角算子，不切换到旧骨基线的 centered-FD 角算子。
输入依赖仍在原工作目录。球体 FLUKA 对照见下文及 `FLUKA_REFERENCE.md`。

每个算例输出：

- `geometry.json`：O/A/B/C、方向、旋转、球内弦长和坐标定义。
- `run_manifest.json`：实际命令、几何、源分布、二进制与阻止本领表哈希和验证状态。
- `sphere_dose_planes.csv`：沿 s 的横向积分单元贡献，已含横向/角度积分权重。
- `dose_world.csv`：相同贡献的全局 X/Y/Z 和 AB 深度。
- `idd_output.txt` / `idd_total_output.txt`：以 AB 深度分箱的初级/总剂量。
- `beam_idd_output.txt` / `beam_idd_total_output.txt`：原始 s 轴求解器结果。
- `idd_beam.csv`：空间剂量图的积分，运行时必须与原始 s 轴结果吻合。

AB 结果由每层局部剂量乘 `ds`，对每个笛卡尔单元在 `X+R` 方向的投影
与 AB 分箱做解析重叠积分，再除 AB 箱宽得到。这样避免旋转后的单元中心
落入同一个分箱所产生的虚假尖峰。球面边界单元仍采用节点掩膜近似，
超出 AB 范围的投影部分在有效分箱内归一化。
不会仅把 s 乘 `cos(alpha+delta)` 来冒充 AB 剂量；横向点具有不同的 AB 深度。
CUDA 使用与原求解器相同的 Eq.112/113 离散能量泛函生成空间剂量，
保留全部度量权重，再核对每层空间积分与原求解器 IDD 的一致性。

## 本轮 40 cm 图与网格

本节已有结果使用修改前的完整球体包围盒，未因默认窗口修改而重算。
新默认 8 cm 全宽下，24 个横向区间的步长为 1/3 cm，32 个区间为 0.25 cm。

默认半径已从 2 cm 改为 20 cm；默认深度步数从 400 改为 2000，
径向步长为 0.02 cm，斜入射步长约 0.019962 cm。
`results/water100-full/sphere_comparison.pdf` 是明确标注 PREVIEW 的新几何图，
采用 2000 深度步、24×24 横向区间、128 能群、5×5 角网格，包含初级和次级粒子。
旧 R=2 cm 数据另存于 `results/water100-radius2-archive/`。

```bash
verification/figure9/venv/bin/python verification/sphere/run_sphere.py \
  --radius 20 --nx 2000 --ny 24 --nz 24 --ng 128 --angles 5 \
  --energy 100 --preview --output verification/sphere/results/water100-preview-new
```

预览图仅供检查新的几何与剂量曲线。半径放大 10 倍后，相同横向节点数的
实际横向步长也放大 10 倍；要保持旧 24×24 网格的横向步长，需约
240×240 横向区间，500 能群、11×11 角度下仅九个主状态数组就约 253 GB，
超过当前单卡显存。因此本轮没有宣称保留旧横向精度或通过网格收敛；
精细研究需要另行优化空间网格或内存布局。默认正式配置仍为 500 能群、11×11 角度。

## CPU 参考及验证

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python \
  docs/projected_boltzmann/solver/spherical_solver.py \
  --radius 20 --nx 2000 --ny 15 --nz 15 --nu 9 --nv 9 \
  --output verification/sphere/results/cpu
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python -m unittest discover \
  -s docs/projected_boltzmann/solver -p 'test_*solver.py' -v
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python -m unittest discover \
  -s verification/sphere -p 'test_*.py' -v
/usr/local/cuda/bin/nvcc -std=c++17 -arch=sm_120 \
  verification/sphere/test_sphere_boundary.cu -o /tmp/test_bfp_sphere_boundary
/tmp/test_bfp_sphere_boundary
/usr/local/cuda/bin/nvcc -std=c++17 -arch=sm_120 \
  verification/sphere/test_gaussian_inflow.cu -o /tmp/test_bfp_gaussian_inflow
/tmp/test_bfp_gaussian_inflow
```

CPU 为独立正确性参考，继承原 CPU 路径的材料公式，默认 primary-only，
不冒充完整 CUDA 次级物理。测试包括解析几何、旋转、点源归一化、
无碰撞射线的存活/逸出、AB 积分守恒和旧长方体回归。
GPU 边界测试直接用全局坐标独立验证 10,206 个状态/斜率结果，覆盖两种偏转符号。
高斯入口 GPU 测试另覆盖 784,080 个状态/斜率结果，检查曲面分批入射、不重复注入
及无碰撞条件下整个高斯轮廓的恢复。

## 数值边界和精度范围

这是**笛卡尔嵌入球域的吸收边界离散**：球外状态及其 DG 斜率清零，
不反射、不周期回灌。CUDA 在两次横向输运半步后施加边界；
CPU 在横向 Heun 子步中也处理边界。此实现不是曲面贴体网格，也不是精确 cut-cell
体积分。球面位置、点源的网格表示和 AB 分箱仍存在空间离散误差，
必须同时加密深度、横向和角度网格后才能作定量研究结论。

当前 CUDA 入口只支持完整内存、标准 Eq.112/113 计分路径，明确拒绝 streaming、
lite、energy-only、额外深度子步和特殊计分开关，避免选项静默绕过球面边界。
独立构建器对所有修改锚点计数并在源码不匹配时报错。
沿用原方程相对入射轴的前向半球投影，不增加后向输运物理项。
目前已完成几何实现、数值验证及球体 FLUKA 参考；尚未完成联合网格收敛认定。

## FLUKA 球体参考

新增的[高斯源径向参考](results/fluka-water100-gaussian-sigma03-20261210/README.md)
使用 sigma_y=sigma_z=0.3 cm，100 MeV，20 万条历史；曲线及 CSV 已保存。
`fluka_reference.py` 现在默认使用高斯束，`--sigma-yz 0` 可恢复点源。
旧 `results/fluka-water100` 仍为空间点源，和当前默认 BFP 高斯束不同，不能作为同源误差基准。
对比入口会根据两边源宽度标注差别；要复现旧同源比较需让 BFP 使用 `--point-source`。

本轮结果摘要见 [FLUKA_REFERENCE.md](FLUKA_REFERENCE.md)。

本机 FLUKA 4-5.2 可直接重跑相同几何的独立参考：

```bash
verification/figure9/venv/bin/python verification/sphere/fluka_reference.py \
  --histories 50000 --cycles 4 --output verification/sphere/results/fluka-water100-new
verification/figure9/venv/bin/python verification/sphere/compare_fluka.py \
  --fluka verification/sphere/results/fluka-water100-new
verification/figure9/venv/bin/python verification/sphere/plot_sphere.py \
  verification/sphere/results/water100-full \
  --fluka verification/sphere/results/fluka-water100-new
```

已完成的 20 万历史/方向参考位于 `results/fluka-water100/`，包括 FLUKA 原始输入、
逐批输出、随机数状态、合并统计及 `comparison_metrics.json`。
详见该目录 `README.md`。参考以 AB 深度直接计分，2000 个箱、0.02 cm 箱宽；
总剂量、全部质子和 BEAMPART 分开记录，不把这些物种定义混为一谈。
原始 USRBIN 为 GeV/g/入射粒子，乘 40×40 cm² 及 1000 后与现有 IDD 使用相同单位。
FLUKA 的高斯动量宽度对应标称能量标准差 1 MeV；并非严格高斯动能。
当前 BFP 预览没有网格收敛，保留其负欠冲；与参考的差不能直接归因于某一个物理项。

## 双高斯入射：初级 σ₁₀₁ 和匹配的 101 次级源

`run_sigma101_mirror.py` 在四个板状算例的汇总已写入项目及桌面两份 PDF 后，
串行计算 Water100、Bone230。每种材料分别计算指向球心和偏离径向 5° 的
两对镜像高斯束；`C`、`C′` 单束等权合并，每个结果按每入射质子计。
网格沿用旧球算例：2000 个深度步、500 个能群、13×13 个角度点、15×15
个横向单元。沿用相同的停止本领、能量涨落、球面边界和 FLUKA 评分，
CPU 端从板状实验相同的材料校准记录生成 13×13 出生表并核对文件哈希。
初级移除使用材料的 σ₁₀₁ 表，次级注入使用匹配的 `ICODE=101` 联合出生核；
次级输运自身的移除率沿用原材料表。没有额外剂量比例系数。

结果位于 `results/sigma101-mirror-dual-20261217/`。`queue.log` 记录进度，
每种材料的 `double_incidence_idd.pdf` 分别绘制 Primary 和 Total 的绝对
IDD 与各自峰归一化 IDD，包含旧 GPU 和同一 FLUKA 参考；`metrics.json`
记录沿 AB 全域的 MAE、RMSE 及峰高、峰位。既有 FLUKA 参考可直接复用，
因为两组束流、介质、球体几何和评分箱并未改变。
