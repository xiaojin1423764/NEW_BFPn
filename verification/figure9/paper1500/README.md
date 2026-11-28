# 扩大横向区域后的重算结果（1500 / 10×10 / 500 / 11×11）

四组均已完成，每组1500步，数据全部有限。各算例输出和实际命令见对应目录。

## 参数

- 深度范围0–40 cm，1500个深度步，dx=0.0266667 cm。
- 横向范围y,z∈[-4,4] cm，用户指定10×10网格，dy=dz=0.8 cm。程序存储含边界的11×11横向节点。
- 能量1–260 MeV，500群。角域u,v∈(-1,1)，每轴11个内部节点。
- 论文§4：sigma_y=sigma_z=0.3 cm、sigma_E=1 MeV、sigma_u=sigma_v=1e-6；water密度1.0、bone密度1.757 g/cm³。
- 保留NEW-BFPn完整投影算子、P1-DG/SIPG/CN与原端点中心一次散射源；经验骨S/T修正关闭，S=T倍率为1。未把模型换成论文小角DST。
- 离散初始束质量归一化，横向梯形求积；这只是固定源常数，不等于逐深度人为修正剂量。
- 正式输出idd_output.txt / idd_total_output.txt 使用论文式(24)材料剂量：主、次分别保留stopping、straggling、loss，未归一化相加；不直接计入三重积分源。
- dose_components_audit.csv 从同一状态逐步输出连续primary和源能量矩，供与旧图诊断计分对照。正式状态推进与生产源码相同；独立副本中的T关闭修正只用于true-stopping诊断，不影响本次推进。

## 相对原PDF红线的最大差（百分点）

| 算例 | 材料Primary I | 按PDF Primary约定 | 材料Total I | 旧含源诊断Total III |
|---|---:|---:|---:|---:|
| water100 | 0.655 | 0.655 | 2.019 | 3.278 |
| water230 | 5.691 | 2.059 | 3.700 | 10.556 |
| bone100 | 2.061 | 2.061 | 2.421 | 2.735 |
| bone230 | 5.944 | 3.243 | 5.621 | 10.219 |

“按PDF Primary约定”在100 MeV采用材料primary，在230 MeV只在计分时去掉primary catastrophic loss；不改变输运态。旧含源total诊断=材料primary+材料secondary−程序使用的端点平均源能量矩，单独归一化；不能将它与材料total混用，也不能在缺少目标sources.json时断言它就是红线生成时的精确计分版本。

上表各曲线先截负，再按自身峰值归一化；误差在PDF矢量顶点与当前深度网格重叠范围内插值比较（PDF首点0.02 cm小于本次首点0.026667 cm，不外推）。这是PDF折线采样误差，不是连续函数严格上界。

水230、骨230 primary相对目标的最大差从原小域配置16.88/18.78 pp降到2.06/3.24 pp。但本次同时采用论文的角域和束宽，并改变深度步长，不能把全部改善都单独归因于横向扩域。此前单独扩域诊断支持边界流失是重要因素。total仍有计分/源项差异，尚不能宣称整图精确复现。

10×10横向网格为用户指定，明显粗于论文80×80；本次不是横向网格收敛验证。物理表沿用BFPn_GPU/BFPn_CPU_Solver/{water,bone}，源核输入与loss表相同这一既有来源限制仍存在。论文参数不能补全缺失的目标图sources.json。

## 验证

- 四组各1500条primary/total与诊断样本，全部有限；日志均正常完成。
- 正式primary与独立材料primary分项逐点一致；total与未归一化primary+secondary之和最大残差不超过约3.2e-15。
- 初始编译及四组2步烟雾测试通过。实测计时及产物SHA-256见validation.json。
- 旧源码main.cu有固定日志文字，可能仍打印secondary loss omitted/source-energy included；本次具体剂量定义以实际参数、分项恒等式及验证数据为准，未用该固定文字推断计分。

## 产物

- comparison.png / comparison.pdf：4×2曲线对比。蓝线是论文材料剂量；绿色诊断曲线在230 MeV primary去掉loss，在total中减去源能量矩；红虚线是原PDF，黑虚线是FLUKA。
- metrics.csv：材料剂量相对FLUKA的R80和平台误差，以及两种计分相对原PDF的误差。
- configuration.json：全部配置。
- <case>/run_manifest.json：实际命令、输入、源码、二进制及参考论文SHA-256。

在new-bfpn根目录重新运行：

```bash
verification/figure9/venv/bin/python verification/figure9/run_paper1500.py
verification/figure9/venv/bin/python verification/figure9/compare_paper1500.py
```

构建入口（独立诊断副本paper-source/，不覆盖旧产物）：

```bash
cmake -S verification/figure9 -B verification/figure9/build-paper -DCMAKE_BUILD_TYPE=Release -DSOURCE="$PWD/verification/figure9/paper-source"
cmake --build verification/figure9/build-paper -j 4 --target bfp_full_metric_solver
```
