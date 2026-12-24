#!/usr/bin/env python3
"""Plot one completed FLUKA sphere IDD without a BFP comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path,help='Completed incidence directory containing idd_total.csv')
    args=parser.parse_args()
    folder=args.directory.resolve()
    manifest=json.loads((folder/'run_manifest.json').read_text())
    if manifest['status']!='complete':
        raise ValueError('FLUKA run is incomplete')
    data=np.loadtxt(folder/'idd_total.csv',delimiter=',')
    x,dose,relative_error=data.T
    error=dose*relative_error/100
    peak=int(np.argmax(dose))
    geometry,beam=manifest['geometry'],manifest['beam']
    width=beam.get('sigma_yz_cm',0)
    source=f'Gaussian beam: sigma_y = sigma_z = {width:g} cm' if width else 'Point beam'
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for ax in axes:
        ax.plot(x,dose,color='#176b9a',lw=1.6,label='FLUKA total dose')
        ax.fill_between(x,dose-error,dose+error,color='#176b9a',alpha=.2,label='1 standard error')
        ax.set(xlabel='AB depth X + R [cm]',ylabel='IDD [MeV cm²/g per incident proton]')
        ax.grid(alpha=.2)
    axes[0].set(xlim=(0,2*geometry['radius_cm']),ylim=(0,None),title='Full depth')
    axes[0].legend(fontsize=8)
    axes[1].set(xlim=(max(0,x[peak]-2),min(2*geometry['radius_cm'],x[peak]+1)),
                ylim=(0,None),title=f'Peak at {x[peak]:.2f} cm; SE {relative_error[peak]:.3f}%')
    axes[1].axvline(x[peak],color='0.4',ls=':',lw=.8)
    fig.suptitle(f"FLUKA | Water sphere R = {geometry['radius_cm']:g} cm | {beam['energy_MeV']:g} MeV | {folder.name}\n"
                 f"{source} | {manifest['total_histories']:,} histories | bin width {np.median(np.diff(x)):.3f} cm",
                 fontsize=11)
    for suffix in ('png','pdf'):
        fig.savefig(folder/f'idd_curve.{suffix}',dpi=200)
    plt.close(fig)
    metrics=dict(peak_AB_depth_cm=float(x[peak]),peak_IDD_MeV_cm2_per_g_per_proton=float(dose[peak]),
                 peak_relative_standard_error_percent=float(relative_error[peak]),
                 depth_integrated_IDD_MeV_cm3_per_g_per_proton=float(np.sum(dose)*np.median(np.diff(x))),
                 total_histories=manifest['total_histories'],bin_width_cm=float(np.median(np.diff(x))),
                 source=beam,scoring='Full transverse sphere integral of all-particle dose; AB depth X+R')
    (folder/'idd_curve_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2))
    print(folder/'idd_curve.pdf')


if __name__=='__main__':
    main()
