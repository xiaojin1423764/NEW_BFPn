# Water230：41×41 中心加密的完整 primary/secondary 模型

本目录用于用户要求的完整模型：2000 深度步（dx=0.02 cm，40 cm）、500 能群（1–260 MeV）、14×14 横向单元（8×8 cm）、41×41 角内部节点。角域仍为 [-1,1]²，sinh 映射 alpha=3；primary、secondary、横向输运、全度量角扩散、原始 sqrt(q) 能量耦合全部启用。S/T/loss/source 表沿用此前 water230 PCG 对照，不拟合幅值或射程。

## 已完成结果

完整模型已计算至40 cm，用时5233.63 s（约87.2分钟），2000行分量全部有限，pri+sec=total 逐点成立。两套PCG最大真实相对残差约1e-10，无breakdown/maxiter failure。均匀11点完整短程回归最大剂量分量差小于1.14e-13。

| 网格 | Primary MAE / RMSE（pp） | Secondary MAE / RMSE（pp） | Total MAE / RMSE（pp） |
|---|---:|---:|---:|
| 均匀11 | 1.3449 / 1.5513 | 50.8435 / 58.9208 | 0.7414 / 0.9205 |
| 均匀41（历史） | 2.0463 / 2.2669 | 51.1618 / 59.2703 | 1.5654 / 1.8020 |
| 中心加密41，alpha=3 | 2.1395 / 2.3733 | 51.1890 / 59.2999 | 1.6642 / 1.9081 |

本表按每条曲线自身峰值归一化；primary 使用 continuous score。包含灾变损失的 primary_material，中心加密41的 MAE/RMSE 为2.3682/2.9509 pp，均匀41为2.4664/3.0541 pp，因此不同primary计分定义的误差变化不能混同。

中心加密模型的原始primary_material峰高为19.313050（32.56 cm），primary_continuous为19.108655（32.56 cm），secondary为2.825576（32.18 cm），total为21.829459（32.52 cm）。相对均匀41，total峰高增加约0.4170%。入口平台大致不变；单独峰值归一化后平台会下降，因而total MAE/RMSE略增。

Secondary的50–60 pp不是新网格导致的误差爆发：均匀11/41也有同样大的差异。将sec独立归一化到1，凸显其形状与FLUKA total−primary差值不匹配：计算sec在远端呈峰形，参考差值在更浅深度有宽分布。为避免掩盖各分量相对total的大小，PDF另附pri/sec共同以各自total峰值归一化的一页；该口径下，中心加密sec的MAE/RMSE为2.4357/3.2694 pp（total峰值尺度），见common_total_peak_metrics.csv。两种口径均保留，不能混用。

本轮结论：中心加密在完整模型中继续提高峰高，但没有消除与FLUKA的模型/计分偏差；total归一化误差反而略增。接下来定位重点应包括secondary物理含义及source/沉积计分，而不能仅用降低FLUKA MAE选择角网格。

图：[完整IDD与误差PDF](idd_comparison.pdf)、[IDD预览](idd_comparison.png)、[MAE/RMSE柱图](mae_rmse.png)、[pri/sec共同total峰值归一化](components_common_total_peak.png)。

## 完整模型适配

继承上一轮原型的物理矩形 Q1 刚度、节点面积质量矩阵、初始质量归一化和 dose 求积。新增：

- P2 的解析角分布按实际输出节点面积离散并归一化为条件概率 P(in→out)。稀疏源计算前，用 A_in/A_out 把概率转为节点密度转移系数；保留原有输入 q^-1 和弱能量投影。
- 未分辨 P2 的邻点分配采用与坐标距离成反比的权重，内部节点的左右跳跃在投影坐标中无人工平均漂移；仍匹配离散散射角二阶矩。边界节点缺少外部邻点，边界投影仍有原有截断限制。
- 横向输运直接使用映射后的 d_Omend 物理方向，空间网格及数值通量保持原实现。
- 缓存实际 q 和面积系数，避免每个 GPU 计分或能量调用重复求 sinh。已有 --no-spatial-clipping 选项同时传给 primary 和 secondary。
- 弱源的角卷积完成后，旧 primary 均值缓存已不再读取，复用其存储写能量卷积得到的 source。保留原有空间/能量分辨率，减少一个约 1.41 GiB 的相空间数组。此别名仅适用于当前分离弱源路径。

正式及历史锁定源码未替换，修改仅存在于 source/。相对上一轮 primary-only 原型的差异见 *.patch。

## 检查

- 原非均匀 Q1 模块已通过独立 CPU 矩阵/求解对照，本轮只缓存相同的几何量。
- 10 步完整模型烟雾测试通过有限性、primary+secondary=total 和 PCG 残差检查。
- 独立读取实际稀疏源系数，恢复条件概率后检查每个输入节点的行和，再以非恒定输入检查面积加权转移守恒；41 点最大误差分别约 2.22e-15、2.96e-16，见 source_validation.json。
- alpha=0、11 点的完整模型短程回归与已修复 secondary 截负的旧运行前十步比较，避免将新网格错误引入均匀路径。
- 完整2000步结束后检查所有 dose 分量有限、pri+sec=total 及两套角 PCG 的显著真实残差 <1e-9。

## 输出与误差口径

- idd_comparison.pdf / idd_comparison.png：完整 pri/sec/total IDD、峰区、相对 FLUKA 差值，以及 MAE/RMSE。
- mae_rmse.png：各网格的 MAE/RMSE 并排柱图。
- metrics.csv、idd_curves.csv、summary.json：误差和可复用曲线。
- n41_alpha3/：运行日志、原始剂量、输入/源码/二进制哈希与状态。

每条曲线仅在归一化时截去负值，并归一化到自己的峰值；FLUKA 插值到 2000 个计算深度，不作射程平移。全程误差范围 0<x≤40 cm，单位为百分点（pp）；平台范围 0<x<6 cm 且参考归一化值 >0.1。原始 IDD 不截断或归一化。

Primary 主图沿用之前 Figure9 的 continuous score（不含灾变损失）；包含灾变损失的 primary_material 单独列出。Secondary 参考为 FLUKA 原始 total−primary 差值，按自身峰值归一化；它不是独立输运代次计分，解释时须保留这一限制。Total 使用 primary_material+secondary_material。

均匀 41 点参考为历史完整运行，保留当时 secondary 截负行为；均匀11点使用截负修复后的原始数据。故与历史41点的差异包含网格、次级源非均匀适配及截负处理的组合变化，不宣称是纯角网格对照。

## 复现

```bash
verification/figure9/venv/bin/python verification/figure9/run_nonuniform_full_model.py
verification/figure9/venv/bin/python verification/figure9/verify_nonuniform_full_source.py
verification/figure9/venv/bin/python verification/figure9/analyze_nonuniform_full_model.py
```

运行期间 progress.json 记录最后刷入磁盘的深度；主要运行状态为 n41_alpha3/status.json，只有完整计算及检查完成后才标记 complete。完成报告状态见 summary.json。
