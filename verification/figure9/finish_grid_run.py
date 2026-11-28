"""Validate completed grid runs and produce PDF/CSV comparisons automatically."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--wait", action="store_true")
parser.add_argument("--case", choices=["water230", "bone230"])
args = parser.parse_args()
out = args.output.resolve()
cases = [args.case] if args.case else ["water230", "bone230"]
while True:
    if (out / "status.json").exists() and json.loads((out / "status.json").read_text()).get("status") == "cancelled":
        sys.exit("Run cancelled")
    completed = all((out / c / "run.log").exists() and "Solver completed" in (out / c / "run.log").read_text() and "Step timing summary" in (out / c / "run.log").read_text() for c in cases)
    if completed:
        break
    if not args.wait:
        sys.exit("Calculations have not completed")
    time.sleep(20)

records = []
for case in cases:
    folder = out / case
    manifest = json.loads((folder / "run_manifest.json").read_text())
    nx = manifest["user_grids"]["nx"]
    a = np.loadtxt(folder / "idd_output.txt")
    b = np.loadtxt(folder / "idd_total_output.txt")
    d = np.genfromtxt(folder / "dose_components_audit.csv", delimiter=",", names=True)
    assert len(a) == len(b) == len(d) == nx
    assert np.isfinite(a).all() and np.isfinite(b).all() and all(np.isfinite(d[name]).all() for name in d.dtype.names)
    pr = float(abs(a[:, 1] - d["primary_material"]).max())
    tr = float(abs(b[:, 1] - d["primary_material"] - d["secondary_material"]).max())
    assert pr < 1e-10 and tr < 1e-10
    records.append({"case": case, "rows": nx, "all_finite": True,
                    "primary_component_residual": pr, "total_component_residual": tr,
                    "seconds": float(re.search(r"total\s+([\d.]+) s, per step", (folder / "run.log").read_text()).group(1)),
                    "outputs_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in ["idd_output.txt", "idd_total_output.txt", "dose_components_audit.csv"]}})
(out / "validation.json").write_text(json.dumps(records, indent=2))
plot_command = [sys.executable, str(ROOT / "compare_paper1500.py"), "--output", str(out), "--energy", "230"]
if args.case:
    plot_command += ["--case", args.case]
subprocess.run(plot_command, check=True)

def norm(y):
    y = np.maximum(y, 0)
    return y / y.max()

def r80(x, y):
    for i in range(y.argmax(), len(y)-1):
        if y[i] >= .8 >= y[i+1] and y[i] != y[i+1]:
            return float(x[i] + (.8-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i]))
    raise ValueError("No R80")

fig, axes = plt.subplots(len(cases), 2, figsize=(12, 4*len(cases)), layout="constrained", squeeze=False)
grid_rows = []
for row, case in enumerate(cases):
    new = np.genfromtxt(out / case / "dose_components_audit.csv", delimiter=",", names=True)
    old = np.genfromtxt(ROOT / "paper1500" / case / "dose_components_audit.csv", delimiter=",", names=True)
    for col, mode in enumerate(["continuous primary", "material total"]):
        key = "primary_continuous" if col == 0 else "last_total"
        x, y = new["depth_cm"], norm(new[key])
        ox, oy = old["depth_cm"], norm(old[key])
        mask = x >= ox[0]
        residual = 100 * (y[mask] - np.interp(x[mask], ox, oy))
        grid_rows.append({"case": case, "mode": mode,
                          "max_grid_difference_pp": float(abs(residual).max()),
                          "delta_r80_new_minus_previous_mm": 10*(r80(x, y)-r80(ox, oy))})
        target = np.loadtxt(ROOT / "target" / f"{case}_{'primary' if col == 0 else 'total'}.csv", delimiter=",", skiprows=1)
        ax = axes[row, col]
        ax.plot(target[:, 0], target[:, 1], "r--", label="Original PDF")
        ax.plot(ox, oy, label="Previous: 1500 / xy10 / angle11")
        grid = manifest["user_grids"]
        ax.plot(x, y, label=f"Current: {grid['nx']} / xy{grid['ny']} / angle{grid['nmu']}")
        ax.set(title=f"{case} | {mode}", xlabel="Depth (cm)", ylabel="Normalized IDD", xlim=(0, 40))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
fig.savefig(out / "grid_comparison.png", dpi=170)
fig.savefig(out / "grid_comparison.pdf")
with (out / "grid_comparison_metrics.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=grid_rows[0].keys())
    w.writeheader()
    w.writerows(grid_rows)
metrics = list(csv.DictReader((out / "metrics.csv").open()))
by = {(d["case"], d["mode"]): d for d in metrics}
grid = manifest["user_grids"]
lines = [f"# 230 MeV 重算：Nx={grid['nx']}，Ny=Nz={grid['ny']}，Ng=500，角网格{grid['nmu']}×{grid['nom']}", "",
         "已完成算例：" + ", ".join(cases) + "。每组输出行数等于深度步数，数据全部有限，材料total与未归一化primary+secondary逐点一致至舍入误差。详见validation.json。", "",
         "横向范围y,z∈[-4,4] cm，深度0–40 cm，能量1–260 MeV，角域u,v∈(-1,1)，sigma_yz=0.3 cm、sigma_E=1 MeV；骨密度1.757、水密度1.0 g/cm³。其余沿用上次论文参数：完整投影模型、S=T倍率1、关闭经验骨修正、初始离散质量归一化及横向梯形求积。", "",
         "## 相对原图PDF红线最大差（百分点）", "",
         "| 算例 | Primary按原图计分 | 材料Primary | 材料Total | 含源诊断Total |", "|---|---:|---:|---:|---:|"]
for case in cases:
    p, t = by[case, "primary"], by[case, "total"]
    lines.append(f"| {case} | {float(p['diagnostic_vs_pdf_max_pp']):.3f} | {float(p['material_vs_pdf_max_pp']):.3f} | {float(t['material_vs_pdf_max_pp']):.3f} | {float(t['diagnostic_vs_pdf_max_pp']):.3f} |")
lines += ["", "原图230 MeV primary约定只在计分时去掉灾变loss；材料primary包含loss。材料total为论文式(24)主、次同式求和，不直接积分散射源。含源诊断total=材料primary+材料secondary−端点中心源能量矩，单独保存，不与材料total混称。", "",
          "comparison.pdf/png 对比FLUKA、目标红线、材料剂量与诊断剂量；metrics.csv包含相对PDF及FLUKA指标。grid_comparison.pdf/png 与上次1500/xy10/angle11结果对照。深度和横向网格同时改变，因此两次结果差异不是单独某一维的收敛率。", "",
          "误差在PDF矢量顶点上的重叠区间插值计算；各曲线截负后按自身峰值归一化。未做幅值拟合、射程平移。当前横向网格仍粗于论文80×80，未宣称完成全部网格收敛或精确复现。完整运行命令、输入与源码/二进制校验值见各case/run_manifest.json。", "",
          "使用的独立paper-source仅增加同状态的剂量分项诊断，未改变此次状态推进；原始归档保留。源码中固定的旧日志文字有部分与实际分支不符，计分定义以本报告、实际命令和分项恒等式为准。", ""]
(out / "README.md").write_text("\n".join(lines))
(out / "status.json").write_text(json.dumps({"status": "complete", "cases": cases, "grid": grid}, indent=2))
print("Validated and plotted:", out, flush=True)
