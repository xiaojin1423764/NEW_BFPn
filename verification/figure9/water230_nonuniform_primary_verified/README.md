# Water230：非均匀 PCG primary 数值验证及 41/61 配对

本轮新运行：2000 深度步至 40 cm、500 能群、primary-only、关闭横向输运，角域保持 [-1,1]²。保留完整 q/G、sqrt(q)、T/loss 和 FLUKA PWATER stopping。横向采用归一化 1×1 单元隔离角度—能量机制；不是完整 14×14 横向输运/secondary 达标试验。

## 数值验证

- 每个实际物理矩形单元重建 Q1 刚度；2×2 Gauss 积分；包含混合项。质量采用正的节点双控制区面积乘 q^-2；这是节点求积集总质量，不是完整一致质量矩阵。
- 独立 Python/CPU 组装与 C++ 刚度、质量、GPU 缓存 q、sqrt(q)、剂量 J 权重逐项比较通过。刚度对称、Dirichlet 刚度最小特征值为正。
- 11 均匀、41/61 强中心加密网格上，五档散射系数，各自检查 delta、物理 Gaussian、带符号输入。GPU/CPU 最大相对解误差 1.41e-10，最大真实相对残差 9.96e-12。
- 已知解析解 chi=(1-u²)(1-v²)，验证 -div(G grad chi)+q^-2 chi=f：负载与误差用独立 5×5 Gauss 积分，检验角刚度与质量权重一起逼近方程。

| N | 相对 L2 误差 | 观察阶 |
|---:|---:|---:|
| 11 | 0.03500277 | — |
| 21 | 0.01089465 | 1.926 |
| 41 | 0.003032857 | 1.978 |
| 61 | 0.001395911 | 1.992 |

- J 加权质量变化与 CN 离散边界移出量核对，最大相对缺口 2.29e-09，落在实际 PCG 残差给出的范数界内；不把有 Dirichlet 边界的角扩散误称为严格零损失。
- 全部新运行的 stopping 剂量由物理角矩独立重建，最大绝对差 1.41e-13；501 个 stopping 面值与输入表插值一致，primary/secondary stopping 数组一致。
- alpha=0 的 11/41 曲线与历史同配置的原始 material 剂量逐点误差 <1e-9；关闭角扩散后，均匀41与非均匀61的 continuous 剂量逐点误差 <1e-9。所有运行 2000 行剂量/角矩有限，显著 PCG 真实残差 <1e-9，无显著 breakdown/maxiter。

## 结果

Primary 主结果使用 continuous score（去灾变损失），material score 的峰值另列在 metrics.csv。相对 FLUKA 时曲线截负后按自身峰值归一化，无深度/幅值拟合。平台为 0<x<6 cm、参考值>0.1（299 点），全区为 0<x<=40 cm，单位 pp。

| 网格 | Continuous 峰值 | 半高宽 mm | 平台 MAE / RMSE pp | 全区 MAE / RMSE pp |
|---|---:|---:|---:|---:|
| n11_alpha0 | 18.596819335 | 27.189820 | 1.855024 / 1.858097 | 1.548370 / 1.701545 |
| n41_alpha0 | 19.078856723 | 25.431046 | 2.424955 / 2.427105 | 2.100785 / 2.326401 |
| n41_alpha3 | 19.127083415 | 25.271500 | 2.480394 / 2.482478 | 2.158332 / 2.394197 |
| n61_alpha3 | 19.131026458 | 25.258451 | 2.484915 / 2.486994 | 2.163056 / 2.399748 |

强中心加密41→61的 continuous 峰值变化为 +0.020615%。角分辨率稳定性与 FLUKA 一致性分别判断；不能仅根据峰高/MAE挑网格。

## 范围与限制

上述检查提供了非均匀离散、实现、求解和计分的数值证据；不构成对全部输入的绝对正确性保证。仅用两档峰值不能给出严格误差上界，解析解试验只覆盖所列平滑方程。Q1/CN 不保证无条件非负，原始负尾部未截断，metrics.csv 保留最小值；截负只用于指标/显示。本轮不改变物理参数或抑制几何耦合，也未实施新 secondary 模型。

原始完整模型求解器不输出 primary-only 分项审计，本轮在隔离 source/ 中仅补上诊断输出，见 primary_scoring_only.patch；所有推进核保持相同。初次缺少输出的运行保留于 failed_missing_primary_audit_n11_alpha0/，不纳入结果。

产物：[对照图](primary_comparison.pdf)、metrics.csv、angular_profiles.csv、continuous_primary_curves.csv、verification.json、mass_balance_verification.json、summary.json。

复现（仓库根目录，Figure9 venv）：

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/verify_nonuniform_primary_accuracy.py
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/verify_nonuniform_primary_mass.py
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_verified_nonuniform_primary.py
```
