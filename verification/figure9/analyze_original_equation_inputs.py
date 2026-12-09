"""Original-equation-only diagnosis: rates, tagged spectra, score and grid."""
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit_original_equation_inputs import OUT,RAW,csvout
from run_primary_elastic_controls import BASE,EVENT
from run_low_energy_stopping_audit import ROOT,write,digest
from analyze_water_dst import normalized
from diagnose_nonuniform_fluka_bias import stats

def tagged():
    p=ROOT/'consistent_source_primary_audit/fluka_primary_tagged/tagged001_PRIMARY_CROSSINGS.csv';a=np.genfromtxt(p,delimiter=',',names=True)
    _,idx=np.unique(np.column_stack((a['history'],a['plane'])),axis=0,return_index=True);a=a[np.sort(idx)]
    rows=[];m=np.memmap(EVENT/'primary_moments.bin',dtype='float64',mode='r',shape=(2000,500,8));h=.518;E=1+(np.arange(500)+.5)*h
    for depth in np.unique(a['depth_cm']):
        b=a[(a['depth_cm']==depth)&(a['energy_MeV']>=1)];i=round(depth/.02)-1;F=m[i,:,0];f=m[i,:,1];mass=h*F.sum();mean=np.sum(E*h*F+h*h/6*f)/mass;var=np.sum((E**2*h+h**3/12)*F+E*h*h/3*f)/mass-mean**2
        for label,c in [('all',b),('no_prior_elastic',b[b['prior_elastic100']==0]),('prior_elastic',b[b['prior_elastic100']>0])]:
            cos=c['cos_depth'];energy=c['energy_MeV'];median=np.median(energy)
            rows.append({'depth_cm':float(depth),'tag':label,'histories':len(c),'fraction_all_crossings':len(c)/len(b),'mean_MeV':float(energy.mean()),'variance_MeV2':float(energy.var()),'core_sigma_q84q16':float((np.quantile(energy,.84)-np.quantile(energy,.16))/2),'low_tail_fraction_below_ownmedian_minus10':float(np.mean(energy<median-10)),'mean_r2':float(np.mean(1/cos**2-1)),'mean_pathfactor':float(np.mean(1/cos)),'solver_sigma_only_signed_mean':float(mean),'solver_sigma_only_signed_variance':float(var),'solver_sigma_only_mean_r2':float(m[i,:,4].sum()/m[i,:,0].sum())})
    csvout(OUT/'tagged_conditional_comparison.csv',rows);return rows

def main():
    assert json.loads((OUT/'run_list.json').read_text())['complete']
    folders=[BASE,EVENT]+[__import__('pathlib').Path(p) for p in json.loads((OUT/'run_list.json').read_text())['folders']]
    ref=np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt');matched=np.genfromtxt(ROOT/'consistent_source_primary_audit/fluka_matched_dose/matched_dose_MeV_per_cm.csv',delimiter=',',names=True)
    metrics=[];curves={};fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for p in folders:
        d=np.genfromtxt(p/'dose_components_audit.csv',delimiter=',',names=True);x=d['depth_cm'];raw=d['primary_continuous'];y=normalized(raw);err=100*(y-np.interp(x,ref[:,0],normalized(ref[:,1])));err2=100*(y-np.interp(x,matched['depth_cm'],normalized(matched['beam_primary'])))
        n=len(x);m=np.memmap(p/'primary_moments.bin',dtype='float64',mode='r',shape=(n,500,8));mass=m[:,:,0].sum(axis=1)*.518
        metrics.append({'case':p.name,**stats(x,raw),'full_mae_pp':float(abs(err).mean()),'full_rmse_pp':float(np.sqrt(np.mean(err**2))),'fresh_reference_mae_pp':float(abs(err2).mean()),'fresh_reference_rmse_pp':float(np.sqrt(np.mean(err2**2))),'survival_6cm':float(mass[round(6*n/40)-1]),'survival_20cm':float(mass[round(20*n/40)-1]),'survival_32_56cm':float(mass[round(32.56*n/40)-1])})
        curves[p.name]=(x,raw,y,err);ax[0,0].plot(x,raw,label=p.name);ax[0,1].plot(x,y,label=p.name);ax[1,0].plot(x,err,label=p.name)
    ax[0,0].plot(ref[:,0],1000*ref[:,1],'k--',label='FLUKA');ax[0,0].set(xlim=(30,34),title='Original equation: raw primary',ylabel='MeV/cm')
    ax[0,1].plot(ref[:,0],normalized(ref[:,1]),'k--',label='FLUKA');ax[0,1].set(xlim=(0,35),title='Own-peak normalized')
    ax[1,0].set(xlim=(0,35),title='Normalized residual',ylabel='pp')
    rates=np.genfromtxt(OUT/'pooled_g20_min11/event_rates.csv',delimiter=',',names=True);ax[1,1].errorbar(rates['energy_MeV'],rates['rate'],yerr=rates['rate']*rates['poisson_relative_se'],label='Pooled400k sigma101')
    a=np.genfromtxt(RAW[0],delimiter=',',names=True);original=np.loadtxt(ROOT.parents[2]/'BFPn_GPU/BFPn_CPU_Solver/water/cross_total.txt')
    ax[1,1].plot(a['energy_mid_mev'],original,label='Original sigma');ax[1,1].set(xlim=(0,235),title='Nonelastic input, no IDD fit',ylabel='1/cm')
    for i,z in enumerate(ax.flat):z.grid(alpha=.25);z.legend(fontsize=6);z.set_xlabel('Depth cm' if i<3 else 'Energy MeV')
    fig.savefig(OUT/'original_equation_controls.pdf');plt.close(fig)
    csvout(OUT/'metrics.csv',metrics);tags=tagged()
    # Reconstruct restricted score on the pooled sigma-only state, leaving transport unchanged.
    p=OUT/'pooled_g20_min11';d=np.genfromtxt(p/'dose_components_audit.csv',delimiter=',',names=True);faces=np.genfromtxt(p/'stopping_faces_audit.csv',delimiter=',',names=True);table=np.loadtxt(ROOT/'three_bias_sources_checked/restricted_score/restricted001_PWATER_RESTRICTED_GETLET.csv',delimiter=',',skiprows=1);S=np.interp(faces['energy_MeV'],table[:,0],table[:,1]);h=np.diff(faces['energy_MeV']);m=np.memmap(p/'primary_moments.bin',dtype='float64',mode='r',shape=(2000,500,8));w=np.column_stack((h*(S[:-1]+S[1:])/2,h*(S[1:]-S[:-1])/6));score=np.einsum('ngk,gk->n',m[:,:,2:4],w)+S[0]*(m[:,0,2]-m[:,0,3])+d['primary_continuous']-d['primary_stopping'];err=100*(normalized(score)-np.interp(d['depth_cm'],ref[:,0],normalized(ref[:,1])))
    restricted={'scope':'Same transported state, restricted score only; not explicit electron transport.','raw_peak':float(score.max()),'full_mae_pp':float(abs(err).mean()),'full_rmse_pp':float(np.sqrt(np.mean(err**2)))}
    write(OUT/'summary.json',{'complete':True,'metrics':metrics,'tagged':tags,'restricted_score':restricted,'scope':'Original equation unchanged. Baseline binary with jump absent. Only independently measured sigma changes; no angle/T/beam scale fitting. Errors are own-peak normalized percentage points0-40cm. No bone or full coupled validation.'})
    print(json.dumps({'metrics':metrics,'restricted':restricted,'tags':[r for r in tags if r['depth_cm'] in (6,20,32.56)]},indent=2))
if __name__=='__main__':main()
