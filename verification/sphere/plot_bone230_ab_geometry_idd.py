#!/usr/bin/env python3
"""Export separate Primary and matched Total IDD sheets for the A-point control."""
import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

from fluka_reference import write

OUT = Path(__file__).resolve().parent/'results'/'bone230-ab-geometry-control'


def export(folder, case='bone230', shapes=('cuboid', 'sphere')):
    data = np.genfromtxt(folder/f'idd_{case}_ab_geometry.csv', delimiter=',', names=True)
    depth = data['depth_cm']
    np.testing.assert_allclose(depth, (np.arange(2000)+.5)*.02, rtol=0, atol=1e-12)
    metrics = json.loads((folder/'metrics.json').read_text())
    font = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    fontManager.addfont(font)
    plt.rcParams.update({'font.family': ['DejaVu Sans', FontProperties(fname=font).get_name()], 'pdf.fonttype': 42})
    output = []
    for i, stem, label in ((0, 'primary', 'Primary'), (1, 'total_matched101', 'Primary + 匹配 101 次级')):
        fig, ax = plt.subplots(2, len(shapes), figsize=(11.7 if len(shapes)==2 else 8.3, 8.3),
                               sharex=True, layout='constrained', squeeze=False)
        fig.suptitle(f'{case.capitalize()} A 点朝心高斯单束：{label} IDD\n2000 / 500 / 11×11 / yz14，沿 AB 分箱')
        for col, shape in enumerate(shapes):
            title = {'cuboid': '长方体', 'sphere': '球面边界'}[shape]
            g, f = (data[f'{shape}_{code}_{i}'] for code in ('GPU', 'FLUKA'))
            assert np.isfinite(g).all() and np.isfinite(f).all() and min(g.max(), f.max()) > 0
            report = metrics[shape][label]
            v = report['regions']['0_40']
            ax[0, col].set_title(f'{title}：原始剂量｜峰高偏差 {report["peak_bias_pct"]:+.2f}%')
            ax[1, col].set_title(f'{title}：各自峰归 1｜0–40 cm MAE / RMSE {v["mae_pp"]:.3f} / {v["rmse_pp"]:.3f} 个百分点')
            for r, model, ref, units in (
                (0, g, f, 'IDD（MeV/cm/入射质子）'),
                (1, np.maximum(g, 0)/g.max(), np.maximum(f, 0)/f.max(), '归一化 IDD'),
            ):
                a = ax[r, col]
                a.plot(depth, ref, 'k--', label='FLUKA', linewidth=1.4)
                a.plot(depth, model, color='#216b9a', label='GPU', linewidth=1.5)
                a.set(xlim=(0, 40), ylabel=units)
                a.grid(alpha=.2)
                a.legend(fontsize=9)
                if r:
                    a.set_xlabel('AB 深度（cm）')
        target = folder/f'{case}_ab_{stem}_idd.pdf'
        temp = folder/f'.{target.name}.tmp'
        fig.savefig(temp, format='pdf')
        plt.close(fig)
        temp.replace(target)
        output.append(target.name)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--wait', action='store_true')
    a = p.parse_args()
    status = a.output/'split_idd_plot_status.json'
    try:
        if a.wait:
            write(status, dict(state='waiting_for_geometry_control'))
            while True:
                s = json.loads((a.output/'status.json').read_text())
                if s['state'] == 'failed':
                    raise RuntimeError(s.get('error', 'geometry control failed'))
                if s['state'] == 'complete':
                    break
                time.sleep(4)
        write(status, dict(state='plotting'))
        write(status, dict(state='complete', files=export(a.output)))
    except Exception as exc:
        write(status, dict(state='failed', error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
