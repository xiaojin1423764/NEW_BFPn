# 重启前的数据保存记录

已保存并逐文件校验归档：

`bone230_psi_order_20261130T115820Z.tar.gz`

归档包含 189 个结果、源码、算子、输入表和二进制文件，逐文件 SHA-256
记录在同名 `.manifest.json` 中；归档本身的摘要在 `.tar.gz.sha256` 中。
归档写入完成后已执行磁盘同步。原始结果也保留在
`../bone230_fluka_S/` 下。

已完成并落盘的数据：

- 11×11、21×21：0–40 cm，2000 步，各有 100 万行 ψ₁/ψ₂ 积分输出。
- 11×11、21×21、41×41：0–10 cm，500 步，各有 25 万行积分输出。
- 论文式 (25) 的前 10 cm 误差、观察阶、CSV 和 PDF/PNG。

**41×41 的 0–40 cm 运行未完成。** 暂停时最近日志是第 700 步、14 cm。
原程序没有磁盘检查点；中间相空间分布和未写出的 ψ 历史仅保留在暂停的
进程与显存中，重启后会丢失。归档里的积分表不能用于恢复完整相空间状态。
因此重启后需要从深度零重新执行这组 41×41 全程运行；11/21 和已经完成的
41×41 前 10 cm 数据无需重算。

另外保存了 `baseline_operators/` 中的两个旧基线角算子，哈希和原始 `/tmp`
目标路径见 `baseline_operators.json`，可恢复 `verify_bone_baseline.py` 所需文件。

重启后的操作顺序（仓库根目录执行）：

1. 校验归档，在本目录执行 `sha256sum -c bone230_psi_order_20261130T115820Z.tar.gz.sha256`。
2. 如 `/tmp/new-bfpn-centered-fd-angle` 已清空，创建该目录，并将本目录的
   `baseline_operators/*.bin` 复制进去，保留文件名。
3. 从归档提取 `operators/compact-dst/`，将其中的文件恢复到
   `/tmp/new-bfpn-psi-order-angle/`；也可以重新运行
   `prepare_compact_psi_angle.py 11`、`21`、`41` 生成。
4. 如需重建程序，可用 `prepare_psi_order_source.py` 重新生成临时源码后构建；
   原构建二进制和归档中的 `binary/bfp_full_metric_solver` 都已保存在持久磁盘。
5. 保留并重命名未完成的 `../bone230_fluka_S/n41_ny8_steps2000` 目录，随后执行
   `OPENBLAS_NUM_THREADS=1 python3 verification/figure9/run_psi_order.py 41 --steps 2000 --lateral 8`。
6. 41×41 完成后执行
   `OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_psi_order.py`。

重启前若只是恢复原暂停进程，可用 `resume_psi_order.py`；它不能在重启后恢复
已经不存在的进程。切勿把暂停状态当作磁盘检查点。
