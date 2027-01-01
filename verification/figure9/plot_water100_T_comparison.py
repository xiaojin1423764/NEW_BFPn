#!/usr/bin/env python3
"""Plot measured Water T(E) and paper Eq.(27) T(E) used in Water100 runs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT=Path(__file__).resolve().parent
PAPER=ROOT/'results/water100-paper-T-20261227/angle11/gpu/straggling_audit.csv'
MEASURED=ROOT/'measured_T_repair/fine_water_T/zero_path_absolute_T.csv'
OUT=ROOT/'results/water100-paper-T-20261227/angle11/analysis'


def main():
    p=np.genfromtxt(PAPER,names=True,delimiter=',',encoding='utf-8',dtype=None)
    p=p[p['location']=='center']
    m=np.genfromtxt(MEASURED,names=True,delimiter=',',encoding='utf-8')
    rho=1.0 # g/cm^3 for water in the locked Water100 baseline
    tm=p['primary_T_MeV2_cm2_g']*rho
    meas=np.interp(p['energy_MeV'],m['energy_MeV'],m['straggling_MeV2_per_cm'])
    delta=100*(tm/meas-1)
    OUT.mkdir(parents=True,exist_ok=True)
    np.savetxt(OUT/'water100_T_measured_vs_paper.csv',np.column_stack((p['energy_MeV'],meas,tm,delta)),delimiter=',',comments='',header='energy_MeV,measured_T_MeV2_per_cm,paper_eq27_T_MeV2_per_cm,paper_vs_measured_percent')
    fig,axes=plt.subplots(2,1,figsize=(9,8),layout='constrained',sharex=False)
    fig.suptitle('Water100 · straggling coefficient T(E)')
    axes[0].plot(m['energy_MeV'],m['straggling_MeV2_per_cm'],color='#bd672b',label='Measured zero-path T(E)',lw=1.5)
    axes[0].plot(p['energy_MeV'],tm,color='#187b67',label='Paper Eq. (27) T(E)',lw=1.5)
    axes[0].set(xlim=(0,260),xlabel='Proton kinetic energy E (MeV)',ylabel='T(E) (MeV²/cm)',title='Full energy range')
    axes[1].plot(m['energy_MeV'],m['straggling_MeV2_per_cm'],color='#bd672b',label='Measured zero-path T(E)',lw=1.5)
    axes[1].plot(p['energy_MeV'],tm,color='#187b67',label='Paper Eq. (27) T(E)',lw=1.5)
    axes[1].set(xlim=(0,110),xlabel='Proton kinetic energy E (MeV)',ylabel='T(E) (MeV²/cm)',title='Water100 beam-energy region')
    for ax in axes:ax.grid(alpha=.25);ax.legend()
    path=OUT/'water100_T_measured_vs_paper.pdf'
    with PdfPages(path) as pdf:pdf.savefig(fig)
    fig.savefig(OUT/'water100_T_measured_vs_paper.png',dpi=180)
    plt.close(fig)
    use=p['energy_MeV']<=100
    print(json.dumps({'paper_formula':'Eq. (27), solver-generated center values','measured_table':str(MEASURED),
      'water_density_g_cm3':rho,'relative_difference_definition':'100*(paper-measured)/measured',
      'water100_energy_band_MeV':{'mean_abs_percent':float(np.mean(abs(delta[use]))),'max_abs_percent':float(np.max(abs(delta[use])))},
      'all_table_band_MeV':{'mean_abs_percent':float(np.mean(abs(delta))),'max_abs_percent':float(np.max(abs(delta)))},'pdf':str(path)},indent=2))

if __name__=='__main__':main()
