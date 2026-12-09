# Primary 角度初值对照：sampled Gaussian 与显式 delta

新运行：同一归档 PCG 二进制、Water230、primary-only、无横向输运、Nx2000/Ng500、原始 S/T/loss、完整 q/G 和 sqrt(q) 耦合。每个角网格只改变 --discrete-angle-delta；不是完整 FLUKA 达标试验。

| N | sampled Gaussian 峰值 | 显式 delta 峰值 | 全曲线最大差/参考峰 (%) |
|---:|---:|---:|---:|
| 11 | 18.8047535035 | 18.8047535035 | 7.746e-13 |
| 21 | 19.1492849291 | 19.1492849291 | 6.5862e-13 |
| 41 | 19.2836502294 | 19.2836502294 | 8.8433e-13 |

两种初值的 J 加权质量均为 1，节点角分布相同（双精度舍入范围）。检查了每个运行的 2000 行剂量、完整角矩文件有限性和 PCG 真实残差；没有显著 breakdown 或达到迭代上限。各项误差见 comparisons.csv。

**结论：只把 sampled Gaussian 换成显式离散 delta 不能修复峰值的角网格依赖。**初始单位质量在两种写法下相同；真正需要改善的是扩散后角分布及其路径历史的表示。当前结果不能把峰值异常归因于初值归一化写法。

角高阶矩仍随网格显著变化，见 angular_profiles.csv 与 initial_angle_control.pdf。已有机制控制 ../water230_angle_peak_mechanism/README.md 表明：关闭角扩散或仅在能量/匹配计分中置 sqrt(q)=1 后，峰值角网格依赖基本消失。这支持“粗角网格的高阶角矩/路径波动误差，经 sqrt(q) 耦合展宽能量历史”这一机制。置 q=1 仅是诊断，不能作为物理修复。

本次没有实现解析核加平滑余项的完整耦合。该方法必须在每个能量组的减速、角扩散及几何路径历史中保留子网格宽度；只在入口投影一次会重新退化为同一节点 delta。此前非均匀 PCG 实验已有中心加密证据，见 ../water230_angle_peak_nonuniform/README.md；它改善分辨率时继续抬高峰值，因此不能推断会把 FLUKA 平台 MAE/RMSE 降到 1 pp 以下。

复现：python3 verification/figure9/run_primary_angle_initial_control.py。输入/二进制哈希、命令、运行与残差审计保存在每个新运行子目录中。
