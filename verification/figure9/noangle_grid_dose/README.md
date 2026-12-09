# 均匀11/21角网格，关闭角度步的完整模型对照

Water230 的完整模型对照已完成：[结果、误差变化和 PDF](water230_partial/README.md)。角度步关闭后，primary 的11→21误差变化为浮点误差量级；total 的 MAE/RMSE 增加约0.00115/0.00129 pp。角度步开启时，total 增加约0.55879/0.59528 pp。

Water100 的11×11完整模型已完成；21×21 已按用户要求停止在日志记录的第300步，输出不完整，不能用于完整 IDD 误差统计。停止记录见 `water100_angle21_T_old_noangle/stop.json`。
使用旧 T，保留 primary+secondary、横向输运、角度求积，唯一物理开关为 `--no-angle`。

`*_incomplete*` 目录及 `axis_validation*` 目录是中断运行或短步回归，不能用于完整 IDD 误差统计。
最终 Water100 报告及合并报告由 `analyze_noangle_grid_dose.py` 在两组计算完成后生成。

已完成的 primary-only 隔离实验见 [noangle_primary_grid](../noangle_primary_grid/README.md)。
