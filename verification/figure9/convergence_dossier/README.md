# 网格收敛、FLUKA误差与角度求解诊断汇编

主文件：[convergence_and_error_report.pdf](convergence_and_error_report.pdf)，共96页，收入24份专题PDF。

摘要含：深度/能量/角度的对FLUKA MAE/RMSE、曲线自差、误差标量的稳定阶、psi1/psi2阶、深度区间误差和深度极限估计。
所有深度/能量共同500点误差已从已有曲线复算，与原metrics.csv一致；没有重跑GPU或改变物理输入。

| 内容 | 页码 |
|---|---:|
| 综合摘要 | 4–17 |
| 深度与能量网格 | 18–26 |
| 均匀角网格与求解方法 | 27–45 |
| Dose公式与关闭角度步对照 | 46–67 |
| 与 BFPn-GPU 的psi和角度solver比较 | 68–76 |
| 角分辨率、路径历史与非均匀网格 | 77–96 |

完整专题来源/页码见sources_and_pages.csv；输入及输出SHA256见manifest.json。
depth_energy_self_errors.csv另存所有分量的深度/能量曲线自差及有效阶。

注意：首轮cross_project_psi采用匹配实测T/sigma，angle_solver_bridge采用旧T，两批比较不能直接逐项相减。
Water100完整模型no-angle 21网格按要求中止；局部IDD未收入。primary-only Water100的11/21运行完整并已收入。

复现：`verification/figure9/venv/bin/python verification/figure9/build_convergence_dossier.py`
