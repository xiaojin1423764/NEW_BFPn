# 当前计算基线：长方体 σ101 + 匹配的 101 次级源

当前锁定基线为长方体 `σ101 + 匹配的 101 次级源`，四个 case（Water100、Water230、Bone100、Bone230）的输运统一使用论文式 (27) 生成的 `T(E)`，且**不启用 primary elastic jump**。其他标准设置仍为 `11×11` 和 `21×21` 角网格、深度 `0–40 cm`、2000 步、500 能群、横向窗口 `8×8 cm`、`Ny=Nz=14`、投影角域 `[-1,1]²`、束流空间标准差 `0.3 cm`、能量标准差 `1 MeV`。

初级输运使用各材料的 FLUKA ICODE=101 初级核非弹性反应率；次级源使用相同材料、由直接 101 事件匹配得到的出生表。总 IDD 是初级连续剂量加匹配的直接 101 次级质子连续剂量；FLUKA 参考采用相同粒子口径。

锁文件现在区分活动配置和历史归档：活动命令已统一为论文 `T(E)`、无 jump；此前基于实测水 `T(E)` 或启用 Water230 jump 的旧输出仅保存在 `archived_legacy_results`，不能当作新基线曲线。活动配置已锁定，四 case 的标准网格输出需要按此配置重跑后再写入活动输出校验项。

比较用的 **Primary** 是初级连续剂量，**Total** 是初级连续剂量加匹配的直接 101 次级质子的连续剂量，不含把初级移除能量在碰撞点全记入剂量的计分，也不包含其余粒子或未匹配的次级质子。FLUKA 使用相同粒子口径。原始 IDD 使用 `MeV/cm/入射质子`；各自峰归 1 的 MAE/RMSE 用百分点。旧 PCG 和其他单项修正保留作历史对照。

[基线锁文件](cuboid_baseline.lock.json) 记录八组的确切命令、环境变量、输入表、求解器、剂量分项和 FLUKA 参考校验值。数值归档、生成的 CUDA 构建目录和材料表按仓库规则保留在本地；完整验证需要恢复归档和相邻的 `BFPn_GPU` 输入目录。若相邻目录位置不同，可传 `--external`。在仓库根目录运行：

```bash
python3 verification/figure9/verify_cuboid_baseline.py
python3 verification/figure9/verify_cuboid_baseline.py --case bone230 --angle 11 \
  --run-to verification/figure9/results/cuboid-baseline-replay/bone230-angle11
```

第一条只核对档案，不启动计算。第二条先校验再按锁定的命令启动 GPU，输出写入新目录。球区和其他实验的结果不写入基线归档。
