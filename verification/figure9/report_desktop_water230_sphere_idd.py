#!/usr/bin/env python3
"""Render the completed Water230 double-source AB IDDs for the desktop report."""
import argparse
import hashlib
import json

from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from report_water_aligned500_comparison import ROOT, page, text, plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-page', type=int, required=True)
    args = parser.parse_args()
    complete = json.loads((ROOT/'sphere_complete.json').read_text())
    assert complete['state'] == 'complete'
    out = ROOT/'sphere_water230'/'desktop_water230_sphere_idd.pdf'
    plt.rcParams['pdf.fonttype'] = 42
    with PdfPages(out) as pdf:
        for number, (case, label) in enumerate((('radial','朝球心入射'),('tilted5','偏转 5° 入射')), args.first_page):
            source = ROOT/'sphere_water230'/case/'analysis'/'idd.csv'
            assert hashlib.sha256(source.read_bytes()).hexdigest() == complete['cases'][case][str(source.relative_to(ROOT))]
            a = np.genfromtxt(source, delimiter=',', names=True)
            depth = a['depth_cm']
            np.testing.assert_allclose(depth, (np.arange(2000)+.5)*.02, rtol=0, atol=1e-11)
            fig = page(f'Water230 双源球：{label}',
                       '两源对称入射，沿 AB 深度计分；GPU 与 FLUKA 的初级和总 IDD 对比',
                       'Water230 | 球区域 IDD', number)
            axes = fig.subplots(2, 2, sharex='col')
            fig.subplots_adjust(left=.105, right=.91, top=.759, bottom=.178, wspace=.22, hspace=.285)
            notes = []
            for col, (score, field) in enumerate((('Primary','primary'),('Total','total'))):
                g, f = a['GPU_'+field], a['FLUKA_'+field]
                gg, ff = (100*np.maximum(x,0)/x.max() for x in (g,f))
                metrics, = [m for m in complete['metrics'] if m['case'].split()[-2] == case and m['score'] == score]
                d = gg-ff
                np.testing.assert_allclose([np.mean(abs(d)),np.sqrt(np.mean(d*d))],
                                           [metrics['MAE_pp'],metrics['RMSE_pp']],atol=1e-12,rtol=0)
                for row, (gv,fv,unit) in enumerate(((g,f,'IDD (MeV/cm per incident proton)'),(gg,ff,'IDD (% of own peak)'))):
                    ax = axes[row,col]
                    ax.plot(depth,gv,color='#176591',lw=1.45,label='GPU')
                    ax.plot(depth,fv,color='#a45728',lw=1.35,ls='--',label='FLUKA')
                    ax.set(xlim=(0,40),ylabel=unit)
                    ax.grid(alpha=.22)
                    if row == 0:
                        ax.set_title(score,fontsize=11)
                        ax.legend(loc='upper left',fontsize=8)
                    else:
                        ax.set_xlabel('AB depth (cm)')
                notes.append(f"{score} {metrics['MAE_pp']:.3f} / {metrics['RMSE_pp']:.3f}")
            text(fig,.09,.112,'峰归一化 MAE / RMSE（百分点）：'+'；'.join(notes)+'。',10)
            text(fig,.09,.087,'使用 0–250 MeV 拟合截面、匹配的 101 次级源、论文 T(E)，无弹性 jump。',10)
            pdf.savefig(fig)
            plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
