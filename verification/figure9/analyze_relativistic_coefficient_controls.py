"""Report local-evidence-driven controls, preserving absolute dose and state."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_water_dst import normalized
from diagnose_nonuniform_fluka_bias import stats
from run_relativistic_coefficient_controls import OUT, BASE, ROOT


def main():
    original=ROOT/'water230_nonuniform_primary_verified/n41_alpha3'
    reference=np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt')
    fresh=np.genfromtxt(ROOT/'consistent_source_primary_audit/fluka_matched_dose/matched_dose_MeV_per_cm.csv',delimiter=',',names=True)
    cases=[original,BASE]+[OUT/label for label in ['rel_T','lab_angle','rel_T_lab_angle','rel_T_nx4000','rel_T_angle61','rel_T_lab_angle_nx4000']]
    free=OUT/'free_electron_absolute_T'
    if (free/'status.json').exists() and json.loads((free/'status.json').read_text()).get('complete'):
        cases.append(free)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    metrics=[];moments=[]
    for folder in cases:
        assert json.loads((folder/'status.json').read_text())['complete']
        a=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        x=a['depth_cm'];raw=a['primary_continuous'];y=normalized(raw)
        err=100*(y-np.interp(x,reference[:,0],normalized(reference[:,1])))
        errfresh=100*(y-np.interp(x,fresh['depth_cm'],normalized(fresh['beam_primary'])))
        n=len(x);m=np.memmap(folder/'primary_moments.bin',dtype='float64',mode='r',shape=(n,500,8))
        h=.518;e=1+(np.arange(500)+.5)*h
        mass=h*m[:,:,0].sum(axis=1)
        row=dict(case=folder.name,**stats(x,raw),mae_pp=float(np.abs(err).mean()),
                 rmse_pp=float(np.sqrt(np.mean(err**2))),fresh_mae_pp=float(np.abs(errfresh).mean()),
                 fresh_rmse_pp=float(np.sqrt(np.mean(errfresh**2))),
                 J_32p56=float(mass[round(32.56*n/40)-1]))
        metrics.append(row)
        for depth in [6,20,32.56]:
            i=round(depth*n/40)-1;f=m[i,:,0];slope=m[i,:,1];j=mass[i]
            mean=np.sum(e*h*f+h*h/6*slope)/j
            var=np.sum((e*e*h+h**3/12)*f+e*h*h/3*slope)/j-mean*mean
            moments.append(dict(case=folder.name,depth=depth,J_mass=float(j),mean_MeV=float(mean),
                                variance_MeV2=float(var),mean_tan2=float(m[i,:,4].sum()/f.sum())))
        axes[0,0].plot(x,raw,label=folder.name)
        axes[0,1].plot(x,y,label=folder.name)
        axes[1,0].plot(x,err,label=folder.name)
        axes[1,1].plot(x,mass,label=folder.name)
    axes[0,0].plot(reference[:,0],1000*reference[:,1],'k--',label='FLUKA')
    axes[0,1].plot(reference[:,0],normalized(reference[:,1]),'k--',label='FLUKA')
    axes[0,0].set(xlim=(30,34),ylabel='MeV/cm',title='Raw primary dose')
    axes[0,1].set(xlim=(0,35),title='Own-peak normalized')
    axes[1,0].set(xlim=(0,35),ylabel='pp',title='Residual vs FLUKA')
    axes[1,1].set(xlim=(28,34),ylabel='J mass',title='Survival / range-out')
    for ax in axes.flat:
        ax.grid(alpha=.2);ax.legend(fontsize=7);ax.set_xlabel('Depth (cm)')
    fig.savefig(OUT/'coefficient_controls.pdf');fig.savefig(OUT/'coefficient_controls.png',dpi=170)
    plt.close(fig)
    for name,rows in [('metrics',metrics),('state_moments',moments)]:
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(dict(complete=True,metrics=metrics,moments=moments,
        scope='Water230 primary only, no transverse. Theory-based coefficient controls; not fitted to IDD and not a validated new baseline.'),indent=2)+'\n')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    main()
