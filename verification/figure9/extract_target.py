"""Extract the eight red vector polylines from pdftocairo's page-one SVG.

Axis calibration uses the gray horizontal grid lines (0, .2, ..., 1).
The exported points inherit PDF path simplification and are not raw solver data.
"""
import csv
import re
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
tree = ET.parse(ROOT / "target_page1.svg")
paths = list(tree.getroot().iter())
red = [p for p in paths if p.get("stroke", "").startswith("rgb(84.")]
grid = []
for p in paths:
    if not p.get("stroke", "").startswith("rgb(69."):
        continue
    values = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", p.get("d", ""))
    if len(values) == 4:
        x0, y0, x1, y1 = map(float, values)
        if y0 == y1 and abs(x1 - x0) > 300:
            grid.append((x0, x1, y0))

cases = [("water100", 10), ("water230", 40), ("bone100", 10), ("bone230", 40)]
rows = []
for index, path in enumerate(red[:8]):
    case, xmax = cases[index // 2]
    mode = "primary" if index % 2 == 0 else "total"
    points = list(map(float, re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", path.get("d"))))
    assert len(points) % 2 == 0
    xy = list(zip(points[::2], points[1::2]))
    near = [(a, b, y) for a, b, y in grid if a <= xy[0][0] <= b and min(v for _, v in xy) - 1 < y < max(v for _, v in xy) + 1]
    assert len(near) == 6, (case, mode, near)
    a, b, _ = near[0]
    y0 = min(y for _, _, y in near)
    y1 = max(y for _, _, y in near)
    target = ROOT / "target" / f"{case}_{mode}.csv"
    target.parent.mkdir(exist_ok=True)
    with target.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["depth_cm", "normalized_idd"])
        writer.writerows(((x-a)/(b-a)*xmax, (y-y0)/(y1-y0)) for x,y in xy)
    rows.append((case, mode, len(xy)))
print(rows)
