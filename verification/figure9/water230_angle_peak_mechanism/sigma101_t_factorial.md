# Water230：原次级源下的 σ101 / T 两因素对照

[仅含 T 对照的 PDF](../results/water230-sigma-t-factorial-20261217/analysis/water230_sigma101_T_idd.pdf) · [逐项误差 CSV](../results/water230-sigma-t-factorial-20261217/analysis/metrics.csv) · [完整性、输入与曲线哈希](../results/water230-sigma-t-factorial-20261217/analysis/summary.json)

固定 Water230 40 cm、2000 深度步、500 能群、14×14 横向步、原全角度 PCG、原 FLUKA 停止本领输入、原弱次级出生源和原次级移除率。使用旧值、只换初级 σ101、只换 T、同时换两者四种组合，各用 11×11、21×21。T 的替换依照已有全程对照，对主、次粒子使用同一实测 T；无次级联合出生源和初级核弹性跳跃。原 PCG 各档归档作为画图基准，另列同求解器旧值作因果对照。11×11 旧值和只换 T 复用已完成的全程控制；新二进制旧值短跑复现前 12 步的 `idd_output.txt` 和 `idd_total_output.txt`。

曲线分别取 `primary_continuous` 与 `idd_total_output.txt`，后者保持原 PCG 的移除能量计分，不能当作核反应的实测局部沉积。相比 FLUKA 的误差及 11→21 的网格自差分别报告。全局 2,000 点；入口平台沿用项目原口径，`0 < x < min(6 cm, FLUKA 近端 P50)` 且参考归一剂量 >10%，本对照为 299 点。绝对误差用带符号原始值；峰归一误差先截负，除以各曲线原生峰值，再把 FLUKA 插值至 PCG 深度点。没有深度平移。

复现（仓库根目录，第一条使用全新输出目录；如已运行，先检查状态）：

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python \
  verification/figure9/run_water230_sigma_t_factorial.py
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python \
  verification/figure9/report_water230_sigma_t_factorial.py
```

PDF 只展示旧 T 和新 T 的对照；完整两因素结果保留在 CSV 和 JSON 中。纳入的算例均跑完 40 cm，并通过哈希、系数、计分和数值检查。`summary.json` 的 `complete` 为 `true` 即两档四种组合均完成。空项保留为空，不从旧的联合源算例补值。

## 入口上翘与采用决定

[0–6 cm 四图拆分](../results/water230-sigma-t-factorial-20261217/analysis/sigma101_entrance_score_audit.pdf) · [逐点分项差值](../results/water230-sigma-t-factorial-20261217/analysis/sigma101_entrance_score_audit.csv)

11×11 同求解器只换初级率时，首点（0.02 cm）总计分从 4.769411 上升至 6.236029 MeV/cm/入射质子，初级连续沉积从 4.107395 变为 4.106869；增加的 1.466617 几乎全来自 `primary_material − primary_continuous`（0.661837→2.128981），次级计分几乎不动。前 6 cm 共 299 点，平均总计分增加 0.689398，其中非弹性移除计分 +0.744798、初级连续计分 −0.054712、次级计分 −0.000688。总剂量平台对 FLUKA 的绝对 MAE/RMSE 由 0.783952/0.803009 恶化到 1.473351/1.488161；初级连续平台 MAE/RMSE 则由 0.113532/0.115584 改善到 0.058820/0.060345。自身峰归一会放大上翘，但固定旧峰分母也存在上翘。

新表在束流所在群中心 230.215 MeV 为 0.009266 cm⁻¹，旧值为 0.003254 cm⁻¹。两份 FLUKA 样本在邻近高能段分别给出约 0.0090–0.0096 cm⁻¹；此前原初级穿越控制用事件率改善了 6 cm 存活偏差。这支持其作为非弹性事件移除率的量级，不证明全能段无偏。当前总 IDD 把初级移出能量按原规则直接计入当地，原次级仍按原产生模型推进。核事件移出的能量不必都在原地沉积，因此当前总计分上翘不是物理入口剂量增加的证据。

**采用决定：在原次级源和总剂量计分口径下，不把单改 σ101 或含该改动的方案纳入基线。** 表保留用于独立输运诊断；后续若重审，必须分开核对初级终止率、碰撞点局部沉积和出射粒子后续沉积，并通过同口径的总剂量入口验证。既有 21×21 对照仍作为诊断。
