"""Compare exact FLUKA boundary states with signed DG longitudinal moments."""
import csv
import json

import numpy as np

from build_consistent_angle_source import OUT
from run_low_energy_stopping_audit import ROOT, write, digest


def main():
    folder=OUT/'fluka_primary/n200000_seed1230039'
    status=json.loads((folder/'status.json').read_text());assert status['complete']
    a=np.genfromtxt(folder/'water_crossing001_PRIMARY_CROSSINGS.csv',delimiter=',',names=True)
    assert (a['particle']==1).all() and (a['generation']==1).all() and (a['cos_depth']>0).all()
    # Do not double count primary recrossings: use first forward passage per
    # source history/plane. Count and disclose any such records.
    _,first=np.unique(np.column_stack((a['history'],a['plane'])),axis=0,return_index=True)
    repeated=len(a)-len(first);a=a[np.sort(first)]
    assert (a['weight']==1).all()
    h=259/500;e=1+(np.arange(500)+.5)*h
    m=np.memmap(ROOT/'water230_nonuniform_primary_verified/n41_alpha3/primary_moments.bin',dtype='float64',mode='r',shape=(2000,500,8))
    dose=np.genfromtxt(ROOT/'water230_nonuniform_primary_verified/n41_alpha3/dose_components_audit.csv',delimiter=',',names=True)
    reference=np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt')
    rows=[];spectra=[]
    for depth in status['planes_cm']:
        b=a[(abs(a['depth_cm']-depth)<1e-8)&(a['energy_MeV']>=1)]
        energies=b['energy_MeV'];N=len(energies);survival=N/status['histories']
        # Use batch estimates to retain per-history rare-tail sampling variation.
        batch=[]
        for k in range(20):
            c=energies[(b['history']-1)//10000==k]
            batch.append([len(c)/10000,c.mean() if len(c) else np.nan,c.var() if len(c) else np.nan])
        batch=np.array(batch);se=np.nanstd(batch,axis=0,ddof=1)/np.sqrt(20)
        F=m[round(depth/.02)-1,:,0];f=m[round(depth/.02)-1,:,1]
        mass=float(h*F.sum())
        mean=float(np.sum(e*h*F+h*h/6*f)/mass)
        second=float(np.sum((e*e*h+h**3/12)*F+e*h*h/3*f)/mass)
        var=second-mean**2
        # A signed DG spectrum can have negative cell mass: preserve it,
        # avoid reporting probability quantiles for such a distribution.
        quant=np.quantile(energies,[.01,.16,.5,.84,.99]) if N else [np.nan]*5
        cutoff=quant[2]-10 if N else np.nan
        high=np.quantile(energies,.5)+10 if N else np.nan
        row={'depth_cm':depth,'fluka_survival_Ege1':survival,'fluka_survival_se':float(se[0]),
             'solver_J_mass':mass,'survival_ratio_solver_over_fluka':mass/survival if survival else None,
             'fluka_mean':float(energies.mean()) if N else None,'fluka_mean_se':float(se[1]),
             'solver_mean':mean,'fluka_variance':float(energies.var()) if N else None,
             'fluka_variance_se':float(se[2]),'solver_signed_variance':var,
             'fluka_q01':float(quant[0]),'fluka_q16':float(quant[1]),'fluka_median':float(quant[2]),
             'fluka_q84':float(quant[3]),'fluka_q99':float(quant[4]),
             'fluka_core_sigma_q84q16':float((quant[3]-quant[1])/2),
             'fluka_fraction_below_median_minus10MeV':float(np.mean(energies<cutoff)) if N else None,
             'solver_negative_group_mass':float(h*np.minimum(F,0).sum())}
        i=round(depth/.02)-1
        solver_dose=float(dose['primary_continuous'][i])
        ref_dose=float(np.interp(depth,reference[:,0],1000*reference[:,1]))
        # Algebraic attribution, not a transported solution or physical fit.
        # First change count at solver conditional dose, then conditional score.
        count_effect=(mass-survival)*solver_dose/mass
        conditional_effect=survival*(solver_dose/mass-ref_dose/survival) if survival else np.nan
        row.update(solver_primary_continuous=solver_dose,fluka_primary_dose=ref_dose,
                   count_effect_MeV_cm=float(count_effect),conditional_score_effect_MeV_cm=float(conditional_effect),
                   same_conditional_score_matched_count_DIAGNOSTIC=float(solver_dose*survival/mass))
        np.testing.assert_allclose(count_effect+conditional_effect,solver_dose-ref_dose,atol=1e-12)
        rows.append(row)
        hist,_=np.histogram(energies,bins=1+np.arange(501)*h)
        spectra.append((depth,hist/status['histories']/h,F))
    with (OUT/'primary_crossing_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(OUT/'primary_crossing_summary.json',{'complete':True,'histories':status['histories'],
          'discarded_repeated_forward_crossings':repeated,'rows':rows,'crossings_sha256':digest(folder/'water_crossing001_PRIMARY_CROSSINGS.csv'),
          'limits':'FLUKA exact energy at material-identical slab boundaries, forward first passage, JTRACK=1 LTRACK=1, E>=1 MeV. Solver J-weighted signed DG longitudinal current, no transverse transport. Beam/material/physics unchanged; inserting material-identical boundaries may affect adaptive steps. No fit. Batch standard errors use 20 equal history batches; final tiny tails can have signed negative solver variance.'})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    x=np.array([r['depth_cm'] for r in rows])
    axes[0,0].errorbar(x,[r['fluka_survival_Ege1'] for r in rows],yerr=[r['fluka_survival_se'] for r in rows],label='FLUKA first forward crossing')
    axes[0,0].plot(x,[r['solver_J_mass'] for r in rows],label='PCG no transverse')
    axes[0,0].set(ylabel='Primary count/current per incident',title='Primary survival')
    for j,depth in enumerate((6.,30.,32.56)):
        ax=axes.flat[j+1]
        _,ref,sol=next(s for s in spectra if s[0]==depth)
        ax.plot(e,ref,label='FLUKA');ax.plot(e,sol,label='PCG signed DG mean')
        mu=next(r['fluka_median'] for r in rows if r['depth_cm']==depth)
        ax.set(xlim=(max(1,mu-30),mu+15),xlabel='Energy MeV',ylabel='Density per incident / MeV',title=f'{depth:g} cm')
    for ax in axes.flat:ax.grid(alpha=.25);ax.legend()
    fig.savefig(OUT/'primary_crossing_comparison.pdf');plt.close(fig)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
