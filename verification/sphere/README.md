# 球体区域与两种入射

旧长方体研究基线：`7e2915d`（`main`，已推送）。球体研究在
`feature/spherical-domain-incidence` 分支。旧水/骨基线源码和材料系数不变，
CUDA 采用独立生成目录，原始角度、能量和次级源算子继续复用。
已完成的运行、积分守恒与测试结果见 [验证记录](VALIDATION.md)。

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

源为球面 C 上的空间点源、沿 `e_s` 的方向 delta，保留原能量谱。
CUDA 横向采用含中心节点的偶数区间数；CPU 有限体积采用奇数单元数。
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

首次构建生成 `verification/sphere/build-cuda/source` 和二进制。
重复构建时用 `--output` 指定新目录，以免覆盖已研究的源码。
`run_sphere.py --dry-run` 可检查两组命令和几何；
`--incidence radial|tilted` 可单独运行，`--primary-only` 可做初级对照。
默认 runner 采用已有 Water230 PCG 输入清单中的水材料、FLUKA 阻止本领表及
次级源表，默认保留 230 MeV 入射；上面的示例用 `--energy 100` 切换到 100 MeV。
这是水材料的几何研究入口，
并非新生成的 100 MeV FLUKA 基准。`--material bone` 使用已有 PBONE 输入表，
仍保持完整度量 PCG 角算子，不切换到旧骨基线的 centered-FD 角算子。
输入依赖仍在原工作目录，尚未提供球体 FLUKA 对照。

每个算例输出：

- `geometry.json`：O/A/B/C、方向、旋转、球内弦长和坐标定义。
- `run_manifest.json`：实际命令、几何、二进制与阻止本领表哈希和验证状态。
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
```

CPU 为独立正确性参考，继承原 CPU 路径的材料公式，默认 primary-only，
不冒充完整 CUDA 次级物理。测试包括解析几何、旋转、点源归一化、
无碰撞射线的存活/逸出、AB 积分守恒和旧长方体回归。
GPU 边界测试直接用全局坐标独立验证 10,206 个状态/斜率结果，覆盖两种偏转符号。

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
目前完成的是几何实现和数值验证；尚未做球体 FLUKA 校验或精度收敛认定。

## FLUKA 球体参考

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
