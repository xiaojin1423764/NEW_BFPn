# 仅替换sigma_c,t，不加核弹性能量转移项

Water230 primary-only，关闭横向输运，非均匀41×41角网格(alpha3)，500能群，2000深度步至40cm。两条PCG曲线均不含核弹性能量跳跃；使用已有完整原始运行，无重跑或拟合。

- Original sigma; no jump: peak=19.127083 MeV/cm, MAE=2.158332pp, RMSE=2.394197pp, survival32.56cm=0.609592
- Measured sigma; no jump: peak=18.564798 MeV/cm, MAE=2.140752pp, RMSE=2.390887pp, survival32.56cm=0.591401

原始幅度更接近FLUKA，但峰值归一化形状误差几乎没有改善。不是角度/深度网格收敛性验证。

输入运行：water230_nonuniform_primary_verified/n41_alpha3 和 consistent_source_primary_audit/primary_event_sigma。
