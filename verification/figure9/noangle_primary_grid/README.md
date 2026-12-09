# 关闭角度 solver 后均匀11/21网格的 IDD 误差

**Water230 和 Water100 在本次设置下，均匀11×11加密到21×21后，MAE/RMSE 没有可分辨的下降或上升。** 四组运行均使用旧 T、primary-only、关闭横向输运；日志确认角度 solver 调用数为0。角度网格上的初始束流宽度为 `1e-6`，11和21网格都只在中心轴向角节点上有非零初值。关闭角度扩散后，没有机制把 ψ 推到其他角节点，因此两个网格得到相同的 ψ 历史，差异处于浮点舍入量级。

IDD 误差按既定口径计算：求解曲线截负后按自身峰值归一；FLUKA primary 在原生深度点归一，再插值到2000个求解深度；不做深度平移；等权计算 MAE/RMSE，单位为百分点(pp)。`continuous primary` 与 `Eq.108 primary` 分别列出；两种 dose 计分使用同一 ψ，分别为完整角度权重与仅计分时取 q=1。未归一化剂量误差见 `metrics.csv`。

| 算例 | 分量 | dose 计分 | 11×11 MAE / RMSE (pp) | 21×21 MAE / RMSE (pp) | 21−11 ΔMAE / ΔRMSE (pp) |
|---|---|---|---:|---:|---:|
| water230 | primary_continuous | full_angular | 2.422419 / 2.797503 | 2.422419 / 2.797503 | -2.66e-15 / -7.99e-15 |
| water230 | primary_continuous | small_angle_score_only | 2.422419 / 2.797503 | 2.422419 / 2.797503 | -2.66e-15 / -8.44e-15 |
| water230 | primary_eq108 | full_angular | 2.589231 / 3.195354 | 2.589231 / 3.195354 | -1.07e-14 / -1.29e-14 |
| water230 | primary_eq108 | small_angle_score_only | 2.589231 / 3.195354 | 2.589231 / 3.195354 | -1.02e-14 / -1.29e-14 |
| water100 | primary_continuous | full_angular | 1.300393 / 1.794606 | 1.300393 / 1.794606 | -1.78e-14 / -2.44e-15 |
| water100 | primary_continuous | small_angle_score_only | 1.300393 / 1.794606 | 1.300393 / 1.794606 | -1.78e-14 / -2.22e-15 |
| water100 | primary_eq108 | full_angular | 1.297244 / 1.769105 | 1.297244 / 1.769105 | +2.15e-14 / +2.91e-14 |
| water100 | primary_eq108 | small_angle_score_only | 1.297244 / 1.769105 | 1.297244 / 1.769105 | +2.18e-14 / +2.95e-14 |

ψ积分历史的相对 L1 差为 `1.6e−15` 至 `5.1e−15`。因此该实验说明：角扩散关闭且初始 ψ 只占中心角节点时，单纯加密均匀角网格不会改变这个隔离模型的误差。它没有测试角扩散开启后的角度 solver，也没有包含 secondary 或横向输运，不能据此判断完整模型的网格收敛性或把完整模型误差归因到剂量公式。

完整曲线与误差表见 `idd_comparison.pdf`；原始数值及运行参数/输入哈希见 `metrics.csv` 和各运行目录清单。
