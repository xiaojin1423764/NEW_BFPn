"""Full-depth and peak IDD plots for the measured-T repair trial."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_measured_T_repair import ROOT, OUT, BASE, normalized


def main():
    ref = np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt')
    curves = [('FLUKA', ref[:,0], ref[:,1]*1000, '#202020', '--')]
    for name, folder, color, style in [
        ('Original T', BASE, '#377eb8', '-'),
        ('Measured T repair', OUT/'nominal', '#e66101', '-'),
        ('Measured T, half depth step', OUT/'nominal_dx_half', '#7a5195', ':')]:
        assert json.loads((folder/'status.json').read_text())['complete']
        a = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        curves.append((name, a['depth_cm'], a['primary_continuous'], color, style))
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
    fig.suptitle('Water 230 MeV | Primary IDD | Measured-T repair', fontsize=16)
    for col, (xlim, title) in enumerate([((0,40),'Full depth'),((30.5,34),'Peak region')]):
        for row in range(2):
            ax = axes[row,col]
            for name,x,y,color,style in curves:
                ax.plot(x, y if row == 0 else 100*normalized(y), label=name,
                        color=color,ls=style,lw=1.9 if name != 'FLUKA' else 1.6)
            ax.set(xlim=xlim, xlabel='Depth (cm)', title=title,
                   ylabel='Primary IDD (MeV / cm / incident proton)' if row == 0
                          else 'Primary IDD (% of own peak)')
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.23)
            ax.legend(fontsize=9,loc='upper left')
    fig.supxlabel('Primary only; transverse transport off; original equation retained. '
                  'Top: absolute score. Bottom: each curve normalized to its own peak.',fontsize=10)
    fig.savefig(OUT/'primary_idd_full_and_peak.png',dpi=180)
    fig.savefig(OUT/'primary_idd_full_and_peak.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
