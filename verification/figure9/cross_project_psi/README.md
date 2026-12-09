# new-bfpn 与 BFPn_GPU 的 ψ₁、ψ₂ 对照（2026-12-07）

已用两项目的现有 GPU 二进制完成五组 Water230 primary 完整运行。**关闭角扩散时，ψ₁、ψ₂ 的差异全部落在旧项目 6 位文本输出的舍入界内；开启角输运后，差异随深度增加。** 因此本轮支持两项目的 P1 能量系数定义及轴向能量子问题一致，不能据此将完整角输运问题或相对 FLUKA 的误差判定为已正确。

本次比较的是每个能量组的 primary 系数对横向位置与方向积分后的结果，并非完整六维逐点状态。保留符号，不截负、不按峰值归一化。

## 系数定义及积分口径

两边的重构基函数一致：

\[
\psi_h(E)|_{K_g}=\psi_g^1+\psi_g^2\xi_g(E),\qquad
\xi_g=\frac{2(E-E_g)}h,\quad h=0.518\ \mathrm{MeV}.
\]

ψ₁ 是能量组平均值，ψ₂ 是组内线性系数，实际能量导数为 `2*psi2/h`。ψ₂ 可以为负，不能通过截负或比较其单点相对误差判断正确性。

原始坐标积分先比较

\[
A_{k,g}=\int\psi_g^k\,dy\,dz\,du\,dv.
\]

再比较代码使用的纵向 J 电流口径：

\[
\Phi_{k,g}^{\rm new}=\int q^{-3/2}\psi_g^k\,dy\,dz\,du\,dv,
\qquad \Phi_{k,g}^{\rm old}=A_{k,g}^{\rm old},
\quad q=1+u^2+v^2.
\]

后一个等式是旧项目自身的小角度近似。原始坐标积分和 J 电流积分均输出，避免把变量测度差异混为能谱差异。粒子数和能量矩由

\[
N=h\sum_g\Phi_{1,g},\qquad
M_E=\sum_g\left(E_gh\Phi_{1,g}+\frac{h^2}{6}\Phi_{2,g}\right)
\]

重建，不能在计算平均能量时遗漏 ψ₂。

### 输出诊断的两个注意点

1. **旧项目内存诊断缺少横向梯形权重。** `BFPn_GPU/src/bfpm_solver.cu` 的 `energyMomentKernel` 直接对所有空间节点求和。此次 Ny=Nz=1，四节点均为角点，每个梯形权重恰为 1/4；故旧 `energy_moments.txt` 乘 **0.25** 后与实际横向积分一致。这是精确的积分转换，无自由拟合系数。旧 streaming 的另一诊断函数有梯形权重，不能一律把所有旧输出乘 0.25。
2. **当前旧式 `energy_moments` 诊断未乘非均匀角网格面积。** 所以本轮该文本诊断只用于 alpha=0 的均匀角网格。实际当前 alpha=3 结果取自 `primary_moments.bin` 的正确面积及 `q^-3/2` 加权通道，未使用缺少非均匀面积的文本值。这是输出定义限制，不表示推进状态采用了错误面积。

## 对照配置

主对照：Water230，500 能群、E=1–260 MeV、0–40 cm、2000 深度步、41×41 均匀角网格、角域 [-1,1]²、Ny=Nz=1、横向宽度 0.6 cm；primary-only，关闭横向输运。束流 230 MeV、能量宽度 1 MeV，入口质量归一。

两边使用同一 GETLET S、同一独立实测非弹性 sigma、同一[实测 T 名义表](../measured_T_repair/README.md)，相同 paper SIPG 选项和无空间截负选项。主要差别是 full-metric PCG 角算子及角路径耦合与旧项目小角度 DST 算子。未在旧模型中开启额外物理修正。

| 运行目录 | 说明 |
|---|---|
| `old_matched` | BFPn_GPU，相同 S/T/sigma，开启其原有小角度角输运 |
| `new_matched` | new-bfpn，相同输入，开启 full-metric 角输运及 sqrt(q) 能量耦合 |
| `old_noangle` / `new_noangle` | 同一输入，分别关闭两边角扩散，入口沿轴向 |
| `old_published_T` | 旧项目，仅将 T 表换成其发布的水材料经验表，其他设置与主对照相同 |

另直接读取 `measured_T_repair/nominal` 的当前 alpha=3、41×41 中心加密结果，展示实际最近配置。`old_published_T` **不是重放旧 Figure9 的完整配置**：这里只隔离旧经验 T 表的影响，没有混入其 secondary、横向网格或其他设置。

## 结果

关闭角扩散的全深度系数相对 L1 差：

| 系数 | 相对 L1 差 |
|---|---:|
| ψ₁ | 8.5424e−7 |
| ψ₂ | 9.9882e−7 |

逐个值检查旧文本的 6 位有效数字舍入界，最大超界差仅 **2.60e−29**，完全受输出精度限制。因此没有发现能量基函数归一、ψ₂ 符号/倍率或公共轴向能量推进不一致的证据。这是两个离散实现的相互验证，不是相对独立连续解的绝对精度证明。

开启角输运、相同输入与均匀41网格时，J 电流口径的谱差为：

| 深度 cm | ψ₁ 相对 L1 差 | ψ₂ 相对 L1 差 | 旧 N | 新 N | 旧平均能量 MeV | 新平均能量 MeV |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 0.3207% | 0.4881% | 0.946517 | 0.946506 | 204.4632 | 204.4574 |
| 20 | 3.3319% | 5.0502% | 0.831903 | 0.831768 | 134.2161 | 134.1154 |
| 30 | 8.7508% | 12.9633% | 0.747749 | 0.747298 | 58.9055 | 58.3755 |
| 32.56 | 8.6445% | 14.0367% | 0.613924 | 0.583087 | 22.0708 | 21.2478 |

这里相对 L1 差定义为 `sum(abs(new-old))/sum(abs(old))`，对 ψ₁、ψ₂ 分别计算，不是逐点百分误差，也不是 IDD 的 MAE/RMSE。陡峭谱上小幅能量移动即可产生可见 L1 差，不能把它解读为同等比例的平均能量错误。

全深度主对照中，J 电流口径 ψ₁/ψ₂ 的相对 L1 差为 **3.0260%/2.8008%**；在不带 Jacobian 的坐标积分口径下为 **3.0715%/2.8373%**。口径改变不足以消除谱形差异。

实际当前中心加密配置在32.56 cm：N=**0.583731**、平均能量 **21.2154 MeV**；旧项目相同输入均匀41为 N=0.613924、平均能量22.0708 MeV。旧经验 T 表的隔离对照为 N=**0.612251**、平均能量 **22.1243 MeV**，该经验表没有把旧模型的 primary 数量降到当前模型水平。此比较不用于声称哪个模型已匹配 FLUKA。

结果支持继续把关注点放在 full-metric 角输运与 sqrt(q) 路径耦合；这两种模型本身不同，谱不完全重合并不自动意味着某个实现有 bug。若需进一步验证 full-metric 系数的绝对正确性，应在同一角算子上使用独立参考或受控极限，而不是要求完整模型强行复制小角度近似。

## 验证及产物

五组完整运行和两组 10 步预检查均完成。检查了 2000×500 组系数的行数、能群编号、深度位置及有限性，保存命令、输入和二进制 SHA256。新项目的显著 PCG 真实残差 <1e−9、无显著 breakdown/maxiter；旧项目使用 DST，不产生 PCG 审计。分析重新校验了文本数据哈希。

另将10个细组精确投影到5.18 MeV粗组，逐项检查粒子数和一阶能量矩保持，CSV 同时保留两档分组。图中是原0.518 MeV细组。

- [主对照图](psi_at_depths.png)、[所有图 PDF](psi_comparison.pdf)
- [原始坐标积分谱](coordinate_integral_spectra.png)、[J电流谱](physical_current_spectra.png)
- [关闭角扩散重合验证](noangle_validation.png)、[沿深度对照](depth_comparison.png)
- [逐能群 ψ₁、ψ₂](psi_coefficients.csv)、[条件深度状态](depth_state.csv)
- [系数差异](coefficient_differences.csv)、[完整摘要与舍入验证](summary.json)
- [运行脚本](../run_cross_project_psi.py)、[分析脚本](../analyze_cross_project_psi.py)

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_cross_project_psi.py --smoke
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_cross_project_psi.py
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_cross_project_psi.py
```

本轮只新增当前仓库下的运行和分析文件，没有修改 BFPn_GPU 仓库或任何输运模型。原先 FLUKA 投影对照的目标已按用户后续要求切换到两项目比较，本报告没有声称完成 FLUKA ψ 投影验证。
