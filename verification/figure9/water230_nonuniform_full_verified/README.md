# Water230：非均匀 PCG 完整新测试

2000 深度步、40 cm、500 能群、14×14 横向单元、8×8 cm 横向域、41×41 角内部节点、[-1,1]² 角域、sinh alpha=3。开启 primary、secondary、横向输运、全度量角扩散和 sqrt(q) 能量耦合。使用已通过独立矩阵/求解及解析解验证的二进制；不拟合幅值、射程或物理参数。

## 数值检查

- 先完成均匀11、非均匀41各10步完整路径测试，检查 P2 条件概率归一化及面积加权源密度转移守恒。
- 均匀11完整路径各剂量分量与历史已修正 secondary 截负的前10步逐点比较。
- 完整运行检查2000行有限剂量、40 cm终点、primary_material+secondary_material=total；两套显著PCG真实残差<1e-9，无显著breakdown/maxiter。
- 501个stopping面值与输入表插值一致，primary/secondary stopping数组一致。

| 分量 | 平台 MAE / RMSE pp | 0–40 cm MAE / RMSE pp |
|---|---:|---:|
| primary | 2.459242 / 2.461351 | 2.139472 / 2.373260 |
| total | 2.658132 / 2.723326 | 1.664164 / 1.908127 |
| primary_material | 3.494421 / 3.741713 | 2.368198 / 2.950905 |

Primary主指标采用不含灾变损失的continuous计分；total为含损失primary_material加secondary_material。曲线截负后各按自身峰值归一化，FLUKA插值到计算深度，不平移。原始带符号剂量另存raw_components.csv；secondary共同total峰值指标另存common_total_peak_metrics.csv。

图：[完整对照](full_comparison.pdf)。命令、输入/源码/二进制哈希和PCG审计位于各运行子目录。source_validation.json记录完整源项的独立守恒检查；summary.json记录新结果与历史完整运行的差值。

复现：OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_verified_nonuniform_full.py
