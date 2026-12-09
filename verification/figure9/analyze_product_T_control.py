"""Compare conservative product-T and boundary controls without selecting a fit."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_product_T_control import ROOT, OUT, BASE
from run_low_energy_stopping_audit import write
from analyze_water_dst import normalized


def main():
    ref=np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt')
    fresh=np.genfromtxt(ROOT/'consistent_source_primary_audit/fluka_matched_dose/matched_dose_MeV_per_cm.csv',delimiter=',',names=True)
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for label,folder in [('measured_T_split',BASE),('measured_T_split_dx_half',BASE.parent/'nominal_dx_half')]+[
            (label,OUT/label) for label in ('product','product_dx_half','split_noflux')]:
        assert json.loads((folder/'status.json').read_text())['complete']
        d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        x=d['depth_cm'];raw=d['primary_continuous'];y=normalized(raw)
        refnorm=np.interp(x,ref[:,0],normalized(ref[:,1]))
        absolute=raw-np.interp(x,ref[:,0],1000*ref[:,1])
        error=100*(y-refnorm)
        ef=100*(y-np.interp(x,fresh['depth_cm'],normalized(fresh['beam_primary'])))
        n=len(x);m=np.memmap(folder/'primary_moments.bin',dtype='float64',mode='r',shape=(n,500,8))
        assert np.isfinite(m).all()
        mass=.518*m[:,:,0].sum(axis=1)
        rows.append(dict(case=label,peak_MeV_cm=float(raw.max()),peak_depth_cm=float(x[raw.argmax()]),
            mae_pp=float(abs(error).mean()),rmse_pp=float(np.sqrt(np.mean(error**2))),
            absolute_mae_MeV_cm=float(abs(absolute).mean()),absolute_rmse_MeV_cm=float(np.sqrt(np.mean(absolute**2))),
            independent_mae_pp=float(abs(ef).mean()),independent_rmse_pp=float(np.sqrt(np.mean(ef**2))),
            J_32p56=float(mass[round(32.56*n/40)-1])))
        for ax,value in zip(axes.flat,[raw,y,error,mass]):ax.plot(x,value,label=label)
    axes[0,0].plot(ref[:,0],1000*ref[:,1],'k--',label='FLUKA')
    axes[0,1].plot(ref[:,0],normalized(ref[:,1]),'k--',label='FLUKA')
    axes[1,1].scatter([32.56],[.53257],color='black',marker='x',label='FLUKA wide at 32.56')
    axes[0,0].set(xlim=(30,34),ylabel='Primary MeV/cm',title='Absolute IDD, peak')
    axes[0,1].set(xlim=(0,35),ylabel='Own-peak normalized',title='Primary IDD')
    axes[1,0].set(xlim=(0,35),ylabel='Residual (pp)',title='Normalized IDD residual')
    axes[1,1].set(xlim=(30,34),ylabel='J mass',title='Primary survival')
    for ax in axes.flat:ax.set_xlabel('Depth (cm)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(OUT/'comparison.pdf');fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(OUT/'summary.json',dict(complete=True,metrics=rows,
        scope='Same original PDE and coefficients. Product-T is a discretization candidate; noflux is a boundary sensitivity control, not a validated physical repair. Water230 primary only, no transverse.'))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
