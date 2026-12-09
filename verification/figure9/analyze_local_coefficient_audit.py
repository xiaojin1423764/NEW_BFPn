"""Compare thin-foil boundary increments to the unmodified coefficients."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_local_coefficient_audit import OUT, ROOT, digest


def coefficients(e,material='water'):
    """Literal formulas/constants from the locked solver, no fitted factors."""
    composition=[(1,1,.1111),(8,16,.8889)] if material=='water' else [
        (1,1,.042),(6,12,.194),(7,14,.04),(8,16,.425),(11,23,.001),
        (12,24,.002),(15,31,.092),(16,32,.003),(20,40,.201)]
    density=1 if material=='water' else 1.757
    beta2=e*(e+2*938.3)/(e+938.3)**2
    me=.51099895
    t=4*np.pi*(2.8179403262e-13*me)**2*6.02214076e23*sum(
        w*z/a*(1+4*(exc*1e-6)/(3*me*beta2)*np.log(2*me*beta2/(exc*1e-6)))
        for z,a,w in composition
        for exc in [19 if z==1 else (11.2+11.7*z if z<=13 else 52.8+8.71*z)])*density
    gamma=1/np.sqrt(1-beta2)
    velocity=2.998e8*np.sqrt(beta2)
    momentum=gamma*1.673e-27*velocity
    sigma=0.
    for z,a,w in composition:
        reduced=1.673e-27*a/(1+a)
        screen=max(z**(2/3)*((1/137)*9.10956e-31*2.998e8/momentum)**2,1e-10)
        log=np.log((screen+1)/screen)-1/(screen+1)
        length=z*(1.6e-19)**2/(4*np.pi*8.8541878128e-12*reduced*velocity**2)
        sigma+=density*w*6.02214076e23/a*2*np.pi*length**2*log*1e4
    table_path=ROOT/'fluka_unrestricted_stopping'
    table_path=table_path/('water/paper_water_230_stopping001_PWATER_GETLET.csv' if material=='water'
                           else 'paper_bone_230_primary_stopping001_PBONE_GETLET.csv')
    table=np.genfromtxt(table_path,delimiter=',',names=True)
    s=np.interp(e,table['energy_MeV'],table['stopping_MeV_per_cm'])
    return s,t,sigma


def relativistic_variance_ratio(e):
    """Free-electron second moment: finite Wmax and spin-1/2 correction.

    Integral of W^2 d sigma/dW for d sigma/dW proportional to
    (1 - beta^2 W/Wmax + W^2/(2 Etotal^2)) / (beta^2 W^2).
    This is relative to the nonrelativistic free-electron Bohr term, NOT
    relative to the original T including its bound-electron correction.
    Multiplying that whole T by this ratio is a separate, unvalidated
    composition assumption; see theory_verification/README.md.
    """
    gamma=1+np.asarray(e)/938.3
    beta2=1-1/gamma**2
    ratio=.51099895/938.3
    wmax=2*.51099895*beta2*gamma**2/(1+2*gamma*ratio+ratio**2)
    return gamma**2/(1+2*gamma*ratio+ratio**2)*(1-beta2/2+wmax**2/(6*(gamma*938.3)**2))


def stats(a):
    path=a['path_cm'].mean()
    loss=a['energy_in']-a['energy_out']
    dot=a['ux']*a['vx']+a['uy']*a['vy']+a['uz']*a['vz']
    return dict(S=loss.mean()/path,T=np.var(loss,ddof=1)/path,
                continuous_S=a['continuous_MeV'].mean()/path,
                continuous_T=np.var(a['continuous_MeV'],ddof=1)/path,
                sigma=(1-dot).mean()/path,
                tangent_x=np.var(a['vx'],ddof=1)/path,
                tangent_y=np.var(a['vy'],ddof=1)/path,
                drift_x=a['vx'].mean()/np.sqrt(path),
                drift_y=a['vy'].mean()/np.sqrt(path),
                energy_closure_mean=(loss-a['continuous_MeV']).mean(),
                energy_closure_max=float(np.max(np.abs(loss-a['continuous_MeV']))))


def main():
    rows=[]
    for folder in sorted(OUT.glob('**/e*_t*_n*_s*')):
        if not (folder/'status.json').exists():
            continue
        status=json.loads((folder/'status.json').read_text())
        if not status.get('complete'):
            continue
        meta=json.loads((folder/'manifest.json').read_text())
        path=folder/'local001_LOCAL.csv'
        assert digest(path)==status['csv_sha256']
        with path.open() as f:
            names=f.readline().strip().split(',')
        a=np.loadtxt(path,delimiter=',',skiprows=1,dtype=[(n,'f8') for n in names])
        t=meta['thickness_cm']
        forward=(a['n_exit']==1)&(np.abs(a['z_out']-t)<1e-9)&(a['vz']>0)
        np.testing.assert_allclose(a['ux']**2+a['uy']**2+a['uz']**2,1,atol=1e-12)
        np.testing.assert_allclose(a['vx'][forward]**2+a['vy'][forward]**2+a['vz'][forward]**2,1,atol=1e-12)
        assert (a['path_cm'][forward]>=t*(1-1e-7)).all()
        no_nuclear=(a['elastic100']==0)&(a['inelastic101']==0)&(a['other']==0)
        material=meta.get('material','water')
        s,tcoef,sigma=coefficients(meta['energy_MeV'],material)
        for label,mask in [('all_forward',forward),('no_nuclear',forward&no_nuclear),
                           ('no_discrete',forward&no_nuclear&(a['delta103']==0))]:
            b=a[mask]
            assert len(b)>1000
            result=stats(b)
            # Independent history batches retain fluctuation/tail uncertainty.
            batches=[stats(v) for v in np.array_split(b,40)]
            row=dict(case=folder.name,material=material,energy=meta['energy_MeV'],thickness=t,
                     seed=meta['seed'],sample=label,n=len(b),histories=len(a),
                     forward_fraction=float(forward.mean()),
                     nuclear_histories=int((~no_nuclear).sum()),
                     delta_histories=int((a['delta103']>0).sum()),
                     model_S=s,model_T=tcoef,model_sigma=sigma,**result)
            row.update({k+'_se':float(np.std([v[k] for v in batches],ddof=1)/np.sqrt(len(batches)))
                        for k in result})
            row.update(S_ratio=result['S']/s,T_ratio=result['T']/tcoef,sigma_ratio=result['sigma']/sigma)
            row['free_electron_relativistic_T_ratio']=float(relativistic_variance_ratio(meta['energy_MeV']))
            rows.append(row)
    assert rows
    with (OUT/'moments.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Short runs are prefixes of the same seeds; do not pool them as new data.
    selected_rows=[]
    largest_by_seed={}
    for r in rows:
        key=(r['material'],r['energy'],r['seed'])
        largest_by_seed[key]=max(largest_by_seed.get(key,0),r['histories'])
    for material in sorted({r['material'] for r in rows}):
      for e in sorted({r['energy'] for r in rows if r['material']==material}):
        selected_rows.extend(r for r in rows if r['energy']==e and r['material']==material
                             and r['histories']==largest_by_seed[(material,e,r['seed'])]
                             and r['sample']=='no_nuclear')
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for material,e in sorted({(r['material'],r['energy']) for r in selected_rows}):
        selected=[r for r in selected_rows if r['energy']==e and r['material']==material]
        for ax,key,model in zip(axes,['S','T','sigma'],['model_S','model_T','model_sigma']):
            ax.errorbar([r['thickness'] for r in selected],[r[key]/r[model] for r in selected],
                        yerr=[2*r[key+'_se']/r[model] for r in selected],fmt='o',capsize=3,label=f'{material} {e:g} MeV')
    for ax,title in zip(axes,['Mean energy loss / S','Energy variance / T','Mean(1 - cos theta) / sigma_tr']):
        ax.axhline(1,color='black',ls='--',lw=1)
        ax.set(xscale='log',xlabel='Foil thickness (cm)',ylabel='FLUKA / original coefficient',title=title)
        ax.grid(alpha=.2);ax.legend()
    fig.savefig(OUT/'local_coefficients.png',dpi=170)
    fig.savefig(OUT/'local_coefficients.pdf')
    plt.close(fig)
    summary=[]
    for material,e in sorted({(r['material'],r['energy']) for r in selected_rows}):
        selected=[r for r in selected_rows if r['energy']==e and r['material']==material]
        summary.append(dict(material=material,energy=e,histories_per_seed=selected[0]['histories'],
                            S_ratio_range=[min(r['S_ratio'] for r in selected),max(r['S_ratio'] for r in selected)],
                            T_ratio_range=[min(r['T_ratio'] for r in selected),max(r['T_ratio'] for r in selected)],
                            sigma_ratio_range=[min(r['sigma_ratio'] for r in selected),max(r['sigma_ratio'] for r in selected)]))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
