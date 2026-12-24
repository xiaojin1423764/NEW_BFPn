# Water230：固定 S、T，直接用 Tψ 离散能量扩散

固定相同的 FLUKA 停止本领和零路径外推新 T 表（主、次级共用）、原次级源、初级和次级损失系数、输运及计分。40 cm / 2000 深度步、500 能群、横向 14×14。对照是相应网格上已经验证过的「只换新 T」全程计算。两组都使用式（2）；本对照只检验从 Tψ 构造能量通量的离散方式，不检验电子能损的高阶矩。S 的现有弱式与上风通量保留。

现有实现把扩散拆成 `∂E(T ∂E ψ) + ∂E((∂E T) ψ)`，分别计算，其中第二项用了相邻能群中心 T 差。试验实现把 `B=Tψ` 按两端的值插成能群内的一次函数，`B_g^±=T(E_g^±)ψ_g^±`，组内斜率为 `(B_g^+−B_g^−)/ΔE`。然后用 `B` 的跳量和相邻两群的平均 `B` 斜率构造同一个 SIPG 面通量。没有额外的 T 中心差分项。保留原惩罚选择和能量域两端的旧通量，本试验只替换内部离散。

隔离构建的前置检查直接编译两个算子函数，验证常数 T 的一致性（零通量边界）、内部通量相消、两端的旧平均方程通量和对连续线性 B 的零内部扩散残量。运行后核对 T/S 系数、弱次级能量源和次级核的审计文件，同时检查完成步数、计分及 PCG 真残差。图与误差沿用原绝对量和各自峰归一口径。

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python \
  verification/figure9/run_water230_product_straggling.py --angle 11
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python \
  verification/figure9/compare_water230_product_straggling.py
```

## 11×11 全程结果

峰高单位为 MeV/cm/入射质子。两组的峰位相同（初级连续 32.56 cm，总 IDD 32.52 cm）。

| 分量 | 原离散 | 直接用 Tψ 的弱式 | 峰高变化 | FLUKA |
|---|---:|---:|---:|---:|
| 初级连续 | 17.86739462 | 17.86740099 | +0.00000637 | 16.71872 |
| 总 IDD | 20.49691697 | 20.49692270 | +0.00000573 | 16.89344 |

总 IDD 相对 FLUKA 的绝对全局 MAE / RMSE，两组四舍五入到五位小数都是 1.09583 / 1.31168。两组总 IDD 互比的全局 MAE / RMSE 仅为 4.32×10⁻⁷ / 1.66×10⁻⁶，入口平台为 3.06×10⁻⁷ / 5.48×10⁻⁷。在这套网格和系数下，分别差分 T 的处理不足以解释峰偏高；本次未作 21×21 或能群加密对照。

[对比图（第二页为放大差值）](../results/water230-product-straggling-20261217/idd_angle11.pdf) · [误差 CSV](../results/water230-product-straggling-20261217/metrics.csv) · [峰值 CSV](../results/water230-product-straggling-20261217/peaks.csv) · [运行审计](../results/water230-product-straggling-20261217/angle11-ng500-steps2000/status.json)
