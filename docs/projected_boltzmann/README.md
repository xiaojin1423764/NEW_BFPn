# Projected Boltzmann Documentation

这套文档整理投影线性 Boltzmann 方程的核心模型、算子分裂和离散算法，作为后续实现前的数学基线。核心报告不包含并行、显存或数据布局设计。

## 文件结构

```text
docs/projected_boltzmann/
├── README.md
├── implementation_spec.md
├── build/                         # LaTeX auxiliary files and logs
├── pdf/                           # final PDF reports
├── source/
│   ├── algorithm_for_projected_boltzmann_core.tex
│   ├── algorithm_for_projected_boltzmann_full.tex
│   └── energy_transport_angle_gpu.tex
├── assets/
│   └── 5b17e9abf81054c0709c02e767a2ba4.jpg
├── references/
│   └── 2504.00340v1.pdf
└── idd/                    # FLUKA 总剂量 IDD 曲线、CSV 和后处理脚本
```

## 报告选择

- `pdf/algorithm_for_projected_boltzmann_core.pdf`：后续编码优先阅读的精简报告，只保留核心数学算法。
- `pdf/algorithm_for_projected_boltzmann_full.pdf`：完整扩展报告，包含详细推导和实现背景。
- `pdf/energy_transport_angle_gpu.pdf`：早期相关整理，仅作为补充参考。

## FLUKA IDD

`idd/idd_total_curves.png` 和 `idd/idd_total_curves.pdf` 是按照参考论文参数
从 FLUKA `fort.51` 总剂量结果提取的水/骨 100 MeV、230 MeV 积分深度剂量曲线；
对应的逐深度数据在 `idd/idd_*_total.csv` 中，提取脚本为
`idd/generate_idd_curves.py`。完整报告 PDF 的第 10 节已嵌入该图。

## 编译

在 `source/` 目录执行：

```bash
cd docs/projected_boltzmann/source
xelatex -interaction=nonstopmode -halt-on-error \
  -output-directory=../build algorithm_for_projected_boltzmann_core.tex
xelatex -interaction=nonstopmode -halt-on-error \
  -output-directory=../build algorithm_for_projected_boltzmann_full.tex
mv ../build/algorithm_for_projected_boltzmann_core.pdf ../pdf/
mv ../build/algorithm_for_projected_boltzmann_full.pdf ../pdf/
```

完整报告的独立显示公式按“节号.节内序号”自动编号，正文使用 `\eqref` 引用；节前两个方程使用 `0.1`、`0.2`，阅读导览沿用 `1A` 节前缀。原论文自身的式号保持原样。修改公式后请连续运行两次 XeLaTeX，以更新交叉引用。

完整报告引用的方程图片位于 `../assets/`，不要从源文件目录删除或改名。
编译产生的 `.aux`、`.log` 和 `.out` 会放在 `build/`，最终 PDF 保存在 `pdf/`。

## 后续实现入口

建议先阅读 `implementation_spec.md`，然后按以下顺序实现并验证：

1. 能量 (P^1)-DG/SIPG 与 Crank--Nicolson；
2. 灾变源投影和端点中心化；
3. MUSCL--Heun 横向输运；
4. 完整度量角度扩散和 PCG；
5. Strang 组合、剂量和守恒检查。
