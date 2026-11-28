# Water230：仅用式 (112)+(113)

**固定基线。** 用户指定 `comparison.pdf` 为后续 water 230 MeV 对照的基线。
`baseline.lock.json` 固定本目录图、剂量数据、原始运行和二进制的 SHA-256；
`score_eq112_113.py` 拒绝覆盖本目录。后续运行应写入新目录并与本基线比较。
在 new-bfpn 根目录执行 `verification/figure9/venv/bin/python verification/figure9/verify_baseline.py`
可核对基线及输入表。基线代表本次计算结果，不代表已经与目标 PDF 红线重合。

使用已完成的 Nx2000、Ny=Nz=14、Ng500、角11×11 状态和同步剂量分项；
横向域8×8 cm，S=T=1。本脚本读取指定运行的状态分项，不重新推进状态。
实际输入、源项实现与运行说明见 validation.json 的 source_run 和 run_note。

- primary：式 (112)，含 stopping、straggling、catastrophic loss。
- secondary：式 (113)，保留相同三项。
- total：先相加未归一化的 primary 和 secondary，再除以 total 自身峰值。

不直接加入/扣除三重积分源能量，不加角扩散剂量项，不删除 primary loss。
源项仍参与 secondary 状态的推进，这是式 (113) 通过状态间接包含源的方式。
分项已与原求解器2000步输出逐点核对，见 validation.json。

comparison.pdf/png 只显示上述定义，CSV 和三个 TXT 保留原始分量。
目标 PDF 的230MeV primary 明确去掉了 loss 计分项，故其与式 (112)
的直接差异包含定义不同的影响，不能将该差异全部视为数值误差。
此前关于材料 total 的能量账本疑问仍需独立核查；这里严格按用户指定公式输出。
