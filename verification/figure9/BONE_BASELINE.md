# Bone 计算基线（11×11）

后续 bone100 和 bone230 的完整输运对照，统一使用已完成的 **centered FD + DST-I
角算子、弱形式次级源、FLUKA PBONE 阻止本领表** 路径。两个能量均选 11×11
角网格、14×14 横向网格、500 能群和 2000 深度步；bone100 计算到 10 cm，
bone230 计算到 40 cm。初级和次级质子都使用同一 PBONE (S(E)) 表。
T(E)、损失项、源项和计分设置由各自的运行清单固定。

| 算例 | 固定运行 | 总剂量 R80 − FLUKA | 总剂量全程 MAE / RMSE |
|---|---|---:|---:|
| bone100 | [11×11 运行](eq112_113_weak_reference_secondary/centered_fd_bone100/angle11/fluka_S/run_manifest.json) | +0.005 mm | 0–10 cm: 0.361 / 0.631 pp |
| bone230 | [11×11 运行](eq112_113_weak_reference_secondary/centered_fd_bone230/fluka_stopping/angle11/full/run_manifest.json) | −0.073 mm | 0–25 cm: 0.821 / 0.975 pp |

[锁定清单](bone_baseline.lock.json)记录两个运行的剂量、状态、输入表、
求解器、角算子、补丁、FLUKA 参考数据和对比文件的 SHA-256。
在仓库根目录核验：

```bash
python3 verification/figure9/verify_bone_baseline.py
```

重复同一计算路径时使用统一入口，并指定全新的输出目录：

```bash
python3 verification/figure9/run_bone_baseline.py bone100 --output-dir /tmp/bone100-replay
python3 verification/figure9/run_bone_baseline.py bone230 --output-dir /tmp/bone230-replay
```

脚本先校验锁，再从对应运行清单读取求解器、算子、输入与参数；也可加
`--dry-run` 只查看命令。后续试验应从各运行的 `run_manifest.json` 复制命令
和输入，再改用新的输出目录。
对照剂量时使用该基线运行的 `dose_components_audit.csv` 和
`idd_total_output.txt`；图和指标分别见
[bone100 对照](eq112_113_weak_reference_secondary/centered_fd_bone100/README.md) 与
[bone230 对照](eq112_113_weak_reference_secondary/centered_fd_bone230/fluka_stopping/README.md)。
运行脚本本身会拒绝覆盖已有的 `status.json`。

bone230 的 21×21 数据保留为角网格对照；它的全程与平台误差均高于
11×11，因此当前固定的 bone230 对照采用 11×11。
水材料不使用这张 PBONE 表，water230 仍有独立的固定基线。
这个锁定表示后续实验的比较起点，不表示次级源或空间网格误差已经消除。
