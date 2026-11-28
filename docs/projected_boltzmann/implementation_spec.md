# Implementation Specification

本文档把核心报告中的数学对象整理成可直接实现和测试的接口约定。所有深度推进均以 (x) 为演化变量。

## 1. 状态与索引

对每个粒子分量保存两套状态：

- `Up`: 主粒子 (U_p)；
- `Us`: 一次灾变散射粒子 (U_s)。

能量组 (g=0,ldots,G-1) 内有两个 (P^1)-DG 模态：

\[
U_g=(U_g^1,U_g^2)^T.
\]

算法算子在调用时应明确固定或遍历以下索引：能量组 (g)、DG 模态、横向位置 ((y,z))、角点 ((u_i,v_j)) 和粒子分量。

## 2. 算子接口

### Energy half-step

输入：`U_in`、半步长度 (h=Delta x/2)、材料系数、可选源 `Q`。

输出：`U_out`，满足

\[
\left(I-\frac h2L_E\right)U^{+}
=\left(I+\frac h2L_E\right)U^{-}+hQ.
\]

`L_E` 必须包含：

- 确定性能量损失 (c_{ij}\partial_E(Sf))；
- 能量涨落 (c_{ij}\partial_E^2(Tf)/2)；
- 灾变碰撞损失 (-\ell_{g,ij}f)。

能量方向只耦合 (g-1,g,g+1)，每个能量组是 (2\times2) 块。主粒子源取零；二次粒子使用端点中心源。

### Catastrophic source

输入：主粒子半步端点 (U_p^-,U_p^+)。

输出：二次粒子源

\[
Q^{\rm mid}=\frac12\left[C(U_p^-)+C(U_p^+)\right].
\]

能量转移满足 (g\le g')。若源核含非线性正部操作，必须分别计算两个端点再平均。

### Transverse transport

输入：固定 ((g,\ell,u_i,v_j)) 的 (U)，半步长度 (h)。

输出：

\[
U^*=U^n-hL_{\rm tr}(U^n),
\qquad
U^{n+1}=U^n-\frac h2[L_{\rm tr}(U^n)+L_{\rm tr}(U^*)].
\]

每个子步必须重新执行限制器、界面重构和上风通量。若 CFL 不满足，将 (h) 拆为 (N_{\rm sub}) 个连续的小步。

### Angular diffusion

输入：固定 ((g,\ell,y,z)) 的角平面状态 (U)，完整步长 (Delta x)。

先令 (chi=\sqrt q,U)。在每个矩形角单元上使用双线性 (Q^1) 基函数和 (2\times2) Gauss--Legendre 求积，将 (G^{11})、(G^{12})、(G^{22}) 同时组装成对称刚度矩阵 (K_G)。禁止使用会产生棋盘零模的单点降阶积分。均匀网格采用行和质量集块

\[
M_L=\Delta u\Delta v I,
\qquad D_G=-M_L^{-1}K_G,
\]

再求解

\[
(W-\kappa_gD_G)\chi^{n+1}
=(W+\kappa_gD_G)\chi^n.
\]

由于 (D_G) 对称负定，左端矩阵对称正定，使用 PCG；角边界取 (chi=0)。每个内点只与共享单元中的八个邻点耦合，可以按九点 stencil 作 matrix-free 作用，但 stencil 必须来自同一组单元矩阵，不能分别点采样两个混合导数块后再拼接或事后对称化。

## 3. 完整深度步

对主粒子：

```text
Up <- energy_half_step(Up, Q=0, h=dx/2)
Up <- transport_half_step(Up, h=dx/2)
Up <- angular_diffusion(Up, dx)
Up <- transport_half_step(Up, h=dx/2)
Up <- energy_half_step(Up, Q=0, h=dx/2)
```

对二次粒子，两个能量半步分别使用由主粒子端点得到的 (Q^{\rm mid})。主、次粒子的输运和角扩散算子在物理上相同，但状态彼此不混合。

## 4. 边界约定

- 能量方向：按能量损失方向使用高能侧上风迹；不存在的外部能量组使用齐次 exterior trace，除非明确指定零通量边界。
- 横向输运：入流边界置零，出流边界使用内部重构值。
- 角度扩散：对 (chi) 使用齐次 Dirichlet 边界 (chi=0)。
- 材料界面：系数应在深度步中点取值；若一个步长跨越材料界面，应拆分该步。

## 5. 必须保持的离散关系

- (f_g^-=U_g^1-U_g^2)，(f_g^+=U_g^1+U_g^2)。
- (M_g=\operatorname{diag}(\Delta E_g,\Delta E_g/3))。
- (alpha=2) 是 SIPG 数值惩罚参数，不是物理系数。
- (C) 是灾变源算子；式(41)中的右邻块 (mathbb C_g) 不是 (C)。
- 式(61)中的 (u_i^+=\max(u_i,0))、(u_i^-=\max(-u_i,0)) 与 SIPG 的 (alpha) 无关。

## 6. 验证清单

1. (T=0)、角扩散关闭、无横向速度：高能输入只能向低能移动。
2. (S=T=\sigma_{c,t}=0)：横向高斯分布按 ((u,v)) 平移，Heun 在光滑问题上二阶收敛。
3. 固定能量和位置：验证 (K_G=K_G^T)、(z^TK_Gz>0)、(D_G) 负定以及 CN 左端矩阵对称正定；确认 (2\times2) Gauss 求积没有棋盘零模，并检查 PCG 残差和制造解的二阶网格收敛。有限角域的零 Dirichlet 边界允许质量流出，不应误判为内部非守恒。
4. 归一化的 (K^E,K^\Omega)：灾变源总量和主/次粒子能量转移闭合。
5. 同时开启所有项：检查 Strang 步长加密收敛、总能量闭合和低能截断补偿。
6. 记录每个算子单独的质量、能量和残差诊断，不要只检查最终剂量。

## 7. 剂量接口

能量矩应复用同一个 (L_E)，对每个能量组使用

\[
\mathcal M_g(V)=E_g\Delta E_gV_g^1
+\frac{(\Delta E_g)^2}{6}V_g^2.
\]

局部沉积功率使用主粒子、二次粒子和二次源的同一套离散能量算子；低能边界流出的剩余能量必须作为截断补偿计入。

## 8. CUDA 投影实现约束

`solver/cuda/` 中的集成目标以 `PAPER_SOLVER_ROOT` 为只读参考，在构建目录
生成 overlay，不修改原论文仓库。当前可验证的完整投影 CUDA 路径为：

- full-memory 状态布局 `[energy][yz][v][u]`；
- Eq. (15) 严格 P1-DG/SIPG/CN 能量步，按角点为 `sqrt(q)` 生成独立块三对角因子；
- Q1/2x2-Gauss 完整角度度量和 PCG；
- 灾变源输入角权 `q^{-1}`，IDD/通量/矩积分权 `q^{-3/2}`。

`--streaming-full`、lite-memory 和 legacy energy 路径仍保留在参考程序中，但集成
完整投影目标会主动拒绝它们；这些路径的论文缓存和分块诊断尚未完成逐角点投影，
不能静默当作题图方程的求解器使用。没有完整灾变核表时，应使用 `--primary-only`，
而不是把合成测试核当作物理 IDD。
