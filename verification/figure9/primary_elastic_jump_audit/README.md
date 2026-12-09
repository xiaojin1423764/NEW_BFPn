# Water230 primary 核弹性能量转移对照

Water230, primary-only, no transverse transport; PCG nonuniform41 alpha3; empirical elastic energy-only P1 remap. Independent peak normalization with reference normalized before interpolation; errors are percentage points on 0-40cm. No IDD fitting. Not full coupled/bone validation.

使用独立 FLUKA 原 primary 延续身份匹配的55110次核弹性事件；每个能量箱事件数/primary路径长度给出事件率，出射/入射能量比构造非局部 P1 能量转移。未通过 IDD 曲线拟合参数。

## 数值验证

- GPU算子与独立CPU稀疏更新最大差3.4e-16；与矩阵指数对比，步长减半误差约降至1/4。
- 关闭算子复现历史前10步（见 off_regression/status.json）；所有完整对照检查剂量/角矩有限、PCG真实相对残差<1e-9且无显著breakdown/maxiter。
- P1重映射验证质量不增、能量不增（下边界允许流出），未截断负尾。核弹性事件不是直接删除primary。

| Case | Peak MeV/cm | MAE pp | RMSE pp |
|---|---:|---:|---:|
| baseline | 19.127083 | 2.158332 | 2.394197 |
| event_sigma_only | 18.564798 | 2.140752 | 2.390887 |
| original_sigma_jump64 | 18.088305 | 0.881898 | 1.001745 |
| event_sigma_jump64 | 17.556625 | 0.861226 | 0.987060 |
| event_sigma_jump32 | 17.556798 | 0.860970 | 0.986962 |
| event_sigma_jump128 | 17.557949 | 0.863231 | 0.989483 |
| event_sigma_jump64_dt_half | 17.588621 | 0.906359 | 1.038506 |
| event_sigma_jump64_dt_quarter | 17.592514 | 0.912608 | 1.045712 |

## 32.56 cm primary存活率

FLUKA = 0.531155

- baseline: 0.609592, relative error 14.767%
- event_sigma_only: 0.591401, relative error 11.342%
- original_sigma_jump64: 0.569989, relative error 7.311%
- event_sigma_jump64: 0.552971, relative error 4.107%
- event_sigma_jump32: 0.552941, relative error 4.102%
- event_sigma_jump128: 0.553004, relative error 4.113%
- event_sigma_jump64_dt_half: 0.552814, relative error 4.078%
- event_sigma_jump64_dt_quarter: 0.552773, relative error 4.070%

## 判断与下一步

核弹性能量转移显著降低深部primary存活率偏高，支持它是缺失机制之一。32.56cm存活率相对偏差从14.77%降到4.11%，步长减半后4.08%，改善不依赖单档深度步长。

但MAE/RMSE尚未稳定双双低于1pp：标准步长0.02cm为0.861/0.987pp，减半0.01cm后为0.906/1.039pp。能量比64→128档变化很小（峰值约0.00754%），深度步长对临界达标判断仍有影响。

新增0.005cm步长结果见本表与resolution_comparison.csv；它用于检查趋向，不能用三档步长替代能量网格/角度联合核验证。

下一步优先检查剩余约4%的存活率差：建立核弹性角度—能量联合转移前，先核对现有角扩散系数已包含的核散射贡献，避免重复计入；同时收敛峰区的能量/深度推进。独立确认后再扩展到完整primary+secondary及bone。

## 限制

Elastic angular deflection and correlated energy-angle kernel absent; angular diffusion unchanged. Elastic recoil energy not scored as local deposition. Signed P1 tails preserved; not positivity proof. Fixed10.36MeV rate bins and200000 histories; quantile/depth controls do not establish parent-bin or Monte Carlo convergence.

primary_continuous保留原连续stopping计分。跳跃转移给反冲核/其他粒子的能量没有直接加成本地沉积，不能将本实验当成完整总剂量预测或water/bone<1%达标。

产物：primary_elastic_comparison.pdf、metrics.csv、survival_spectra.csv、resolution_comparison.csv、summary.json。

复现：`verification/figure9/venv/bin/python verification/figure9/run_primary_elastic_controls.py`，随后运行同目录 `report_primary_elastic_controls.py`。
