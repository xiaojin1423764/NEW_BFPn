# 骨组织 230 MeV：日志参数对应的 stopping 替换诊断

后续已用 FLUKA 4-5.2 的 `GETLET` 导出 PBONE 非限制阻止本领真值表；见 [新数据与射程结果](../../fluka_unrestricted_stopping/README.md)。下文保留此前仅用日志参数构造近似表时的诊断记录。

**这不是 FLUKA 真实阻止本领表。** 本项旧诊断执行时，本机无 FLUKA 安装，历史审计的原始 `STOPPING.csv` 也未保存在当前仓库。以下用现有 FLUKA 输出中的参数构造 Bethe 近似，仅量化已知材料参数差异；当时尚未验证真实 FLUKA S(E) 替换后的结果。

## IDD 结果

FLUKA primary R80 = 20.646240 cm。下表为一维能量模型，Ng64000、dx0.01 cm；均去掉 catastrophic-loss 剂量项，截负后按各自峰值归一化。

| 对照 | R80 / cm | 相对 FLUKA / mm | 峰位 / cm | 远端 W80–20 / mm |
|---|---:|---:|---:|---:|
| Original S | 20.940213 | +2.939729 | 20.710 | 3.3663 |
| Log I only | 20.837479 | +1.912393 | 20.610 | 3.3451 |
| Log I + Z/A | 20.861359 | +2.151195 | 20.630 | 3.3502 |
| Log I + Z/A + Tmax | 20.863054 | +2.168138 | 20.630 | 3.3504 |
| T x 0.5 | 20.863987 | +2.177472 | 20.670 | 2.7890 |
| T x 2 | 20.861311 | +2.150705 | 20.570 | 4.2853 |

已知参数共同使一维 R80 缩短 **0.771590 mm**，仍比 FLUKA 偏长 **2.168138 mm**。只改变 I 时缩短约 1.027 mm，但日志 Z/A 较低，会抵消约 0.239 mm；最大能量转移项再抵消约 0.017 mm。不能把单独 I 的效果作为材料参数的净贡献。

T 从 0.5 倍到 2 倍使 R80 的跨度只有 **0.026767 mm**，同时明显改变峰宽和峰位。这个范围内的全局 T 倍率无法解释剩余约 2 mm 的 R80 偏移；该诊断未排除能量相关涨落和非高斯能损模型的影响。

## 能段积分

以下积分比较原公式和日志参数近似；**不是**代码与真实 FLUKA stopping 的直接比较。

| 能段 / MeV | CSDA 缩短 / mm |
|---|---:|
| 1–10 | 0.005202 |
| 10–30 | 0.024682 |
| 30–50 | 0.038065 |
| 50–100 | 0.139445 |
| 100–150 | 0.188500 |
| 150–230 | 0.376978 |

合计 0.772871 mm，其中 73.17% 来自 100–230 MeV。

## 已核验的系数和计算

- FLUKA PBONE 日志：I=101.96 eV、Z/A=0.51890、rho=1.757 g/cm³。原代码：有效 I=105.899058 eV、Z/A=0.519494390。
- 按该日志的 Sternheimer 参数，1–260 MeV 内 density effect 为零，缺少该项不能解释本次范围内的射程偏移。
- 近似表包含 I、Z/A、有限 Tmax；未包含 shell、Barkas、Bloch、Mott 和核阻止本领修正。
- 表格读取与原解析 S 的基线对照：R80 差 -4.49e-07 mm，归一化曲线最大差 9.65e-08；常系数质量/平均能量检验通过。
- stopping-table 输入必须覆盖完整 1–260 MeV 域，单位 MeV/cm；禁止外推。基线的 T、移除截面、入射能谱在 S 替换时固定。

## 下一项需要的证据

需要同一 PBONE 材料的**非限制平均质子阻止本领**，覆盖 1–260 MeV，以区分剩余的 stopping 修正与主粒子能损模型差异。旧 MGDRAW 审计记录的是局部连续沉积/曲线轨迹长度；由于 delta ray 阈值存在，该量不能直接当作非限制平均 stopping。

真实表可保存为 CSV：`energy_MeV,stopping_MeV_per_cm`，再通过 `independent_energy_reference.py --stopping-table PATH` 做相同的一维替换；当前不能据本实验宣布真实 FLUKA S(E) 已解释剩余偏移。

## 复现

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/build_log_stopping_diagnostic.py
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 64000 --dx 0.01 --length 25 --stopping-table verification/figure9/range_shift_diagnostic/log_stopping_controls/log_I_ZA_Tmax_delta.csv
# 对照 baseline.csv、log_I_ZA.csv；涨落诊断增加 --straggling-scale 0.5 或 2。
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_log_stopping_controls.py
```

原始日志路径、SHA-256、系数表及能段积分在 `metadata.json`；各次运行的表路径和 SHA-256 在对应一维结果 JSON；指标在 `summary.json` 和 `idd_metrics.csv`。
