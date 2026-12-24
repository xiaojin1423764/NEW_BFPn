# R=20 cm 球体的 FLUKA 参考

新高斯源的径向与斜入射结果已完成：水、100 MeV、sigma_y=sigma_z=0.3 cm，每方向 20 万条历史。
全粒子 IDD 峰位分别为 AB 深度 7.73 cm（radial）和 7.83 cm（tilted=-5°），
峰处分箱相对标准误分别为 0.42548% 和 0.12564%。
见[高斯源运行记录与曲线](results/fluka-water100-gaussian-sigma03-20261210/README.md)。
新入口 `fluka_reference.py` 默认使用高斯宽度 0.3 cm；`--sigma-yz 0` 可复现下述点源设置。

## 原点源参考

已完成 FLUKA 4-5.2 独立计算：水、100 MeV、R=20 cm、表面点源；径向和上方 5° 入射各 200,000 条历史（4×50,000）。
AB 方向 2000 个箱，箱宽 0.02 cm；种子分别从 1231811 和 1241811 开始，后续批次沿用 FLUKA 保存的随机数状态。

| 入射 | BFP 峰位 cm | FLUKA 峰位 cm | BFP − FLUKA mm | FLUKA 峰处相对 SE | 0–10 cm MAE / RMSE pp |
|---|---:|---:|---:|---:|---:|
| radial | 7.57 | 7.75 | -1.80 | 0.205% | 6.635 / 8.139 |
| tilted | 7.67 | 7.83 | -1.60 | 0.181% | 6.466 / 7.945 |

BFP 仍为 128 能群、5×5 角度、24×24 横向区间的未收敛预览，有负欠冲；不能据此把全部偏差归因于模型物理。
误差按两条曲线各自峰值归一化后计算，单位为百分点 pp；原始幅值和位置未调整。
FLUKA 分别保存全粒子 DOSE、PROTON 和 BEAMPART。与 BFP 初级+次级质子模型的物种及截断计分并非完全相同。
FLUKA 高斯动量 FWHM=0.005499404174618356 GeV/c，在线性关系 dE/dp=β 下对应 σE=1 MeV；这不是严格高斯动能分布。
零空间宽度、零发散；源沿入射方向内移 10⁻⁶ cm 避免边界容差。
FLUKA z 对应实验室 X，AB 深度=z+20；球体内使用 PWATER（ρ=1 g/cm³，H/O 质量分数0.1111/0.8889），球外黑洞吸收。
USRBIN 按整个笛卡尔箱体积归一化；乘1600 cm²横向面积及1000 GeV→MeV后得到 MeV·cm²/g/入射粒子的 IDD，不再按圆形截面面积调整。

- [绝对剂量和峰区对照 PDF](results/water100-full/sphere_vs_fluka.pdf)
- [几何和全深度对照 PDF](results/water100-full/sphere_comparison.pdf)
- [原始运行与合并统计](results/fluka-water100/README.md)
- [数值指标](results/fluka-water100/comparison_metrics.json)

输入、可执行文件与结果哈希、FLUKA 版本、逐批历史数核验均保存在各算例 run_manifest.json；原始输出和随机数状态保留在本地结果目录。
复现入口为 `fluka_reference.py`，比较入口为 `compare_fluka.py`，完整命令见本目录 README。
