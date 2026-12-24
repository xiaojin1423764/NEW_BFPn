#!/usr/bin/env python3
"""Analyze the species deposition and primary elastic transport controls for Water230."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_dose_formula_matrix import errors
from analyze_water_dst import normalized
from run_water230_full_fine_t import ROOT, digest, write
from run_water230_peak_elastic import BASE, PLANES
from run_water230_peak_species import EXISTING, SPECIES

HISTORY=ROOT/'primary_history_attribution'
DX=.02


def table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def read_dose(folder):
    path=folder/'dose_components_audit.csv'
    status=json.loads((folder/'status.json').read_text())
    assert status['complete'] and status['steps']==2000
    assert digest(path)==status['output_sha256'][path.name]
    dose=np.genfromtxt(path,delimiter=',',names=True)
    np.testing.assert_allclose(dose['depth_cm'],np.arange(1,2001)*DX,rtol=0,atol=2e-11)
    return dose


def fluka_energy_budget(folder, raw):
    paths=[EXISTING/'matched001.out',*(folder/f'seed_{seed}/matched001.out' for seed in (2230199,3230199))]
    values=[]
    keys=[]
    input_prompt=[]
    for i,path in enumerate(paths):
        report=path.read_text()
        block=report.split('GeV available per beam particle divided into')[1].split('* ===')[0]
        rows=re.findall(r'^\s*([0-9.E+-]+)\s+\([^)]*\)\s+(?:([0-9.E+-]+)\s+\([^)]*\)\s+)?GeV ([^\n]+)',block,re.M)
        names=[label.strip() for _,_,label in rows]
        assert len(rows)==10 and names[-1]=='missing'
        if keys: assert keys==names
        keys=names
        energy=np.array([float(prompt)*1000 for prompt,_,_ in rows])
        # The original input has no separate decay contribution to these prompt scores.
        assert all(not decay or float(decay)==0. for _,decay,_ in rows)
        np.testing.assert_allclose(energy.sum(),230.,rtol=0,atol=.02)
        np.testing.assert_allclose(energy[:6].sum(),raw[i,:,0].sum()*.01,rtol=0,atol=.02)
        values.append(energy)
        input_prompt.append(digest(path))
    energy=np.stack(values)
    return dict(items={key:dict(mean=float(energy[:,i].mean()),SE=float(energy[:,i].std(ddof=1)/np.sqrt(3)))
                       for i,key in enumerate(keys)},out_sha256=input_prompt,
                unit='MeV per incident proton; rounded FLUKA global energy table. Missing is as labeled by FLUKA, not deposited energy.')


def analyze_species(work,out,off,preliminary):
    x=off['depth_cm']
    d=work/'fluka_species'
    assert json.loads((d/'summary.json').read_text())['complete']
    raw=np.load(d/'seed_scores_MeV_per_cm.npy')
    ref=np.genfromtxt(d/'species.csv',delimiter=',',names=True)
    fx=ref['depth_cm']
    np.testing.assert_allclose(fx,(np.arange(4000)+.5)*.01,rtol=0,atol=1e-11)
    assert raw.shape==(3,4000,5) and np.isfinite(raw).all()
    np.testing.assert_allclose(raw[:,:,0],raw[:,:,1]+raw[:,:,3]+raw[:,:,4],rtol=0,atol=1e-13)
    y=raw.mean(axis=0)
    for k,i in zip(SPECIES,range(5)):np.testing.assert_array_equal(y[:,i],ref[k])
    # Compare at the solver endpoint (interpolate within each independent FLUKA run).
    zpeak=x[off['last_total'].argmax()]
    endpoint=np.array([[np.interp(zpeak,fx,run[:,k]) for k in range(5)] for run in raw])
    # Aggregate aligned 0.01-cm FLUKA bins to the solver's true 0.02-cm CN bins.
    binned=raw.reshape(3,2000,2,5).mean(axis=2)
    aligned=binned.mean(axis=0)
    peak=int(off['last_total'].argmax())
    s30=(fx>=30)&(fx<35)
    fs=[]
    for i,name in enumerate(SPECIES):
        integ=raw[:,s30,i].sum(axis=1)*.01
        vals=endpoint[:,i]
        fs.append(dict(score=name,endpoint_depth_cm=zpeak,endpoint=float(vals.mean()),
                       endpoint_SE=float(vals.std(ddof=1)/np.sqrt(3)),window_area_MeV=float(integ.mean()),
                       window_area_SE=float(integ.std(ddof=1)/np.sqrt(3))))
    table(out/'fluka_species_peak_summary.csv',fs)
    a=dict(primary_continuous=off['primary_continuous'],
           primary_catastrophic=off['primary_material']-off['primary_continuous'],
           secondary_material=off['secondary_material'],total_material=off['last_total'],
           last_halfstep_source_proxy=off['source_energy'])
    result=dict(depth_cm=float(zpeak),fluka=fs,
                model_endpoint={k:float(v[peak]) for k,v in a.items()},
                fluka_global_balance=fluka_energy_budget(d,raw),
                fluka_total_0p02_peak=float(aligned[:,0].max()),
                hist_limit='All species tally partitions use same seed within each subtraction. Endpoint interpolation and aligned bins are distinct. No scaling/offset applied.')
    ledger=None
    if not preliminary:
        ledger=np.genfromtxt(work/'elastic/elastic_off/binned_ledger.csv',delimiter=',',names=True)
        sec=np.genfromtxt(work/'elastic/elastic_off/secondary_score_partition.csv',delimiter=',',names=True)
        np.testing.assert_allclose(ledger['depth_cm'],x,rtol=0,atol=2e-11)
        a.update(secondary_continuous=sec['secondary_continuous'],
                 secondary_catastrophic=sec['secondary_material']-sec['secondary_continuous'])
        result['model_endpoint']={k:float(v[peak]) for k,v in a.items()}
        mask=(x>30)&(x<=35)
        result['cn_integrals_30_to_35_MeV']={k:float(ledger[k][mask].sum()) for k in ledger.dtype.names if k!='depth_cm'}
        result['cn_integrals_0_to_40'] = json.loads((work/'elastic/elastic_off/ledger_summary.json').read_text())
        j=int(np.argmax(ledger['material_removal']))
        result['cn_peak_bin']={k:float(ledger[k][j]/DX) for k in ledger.dtype.names if k!='depth_cm'}
        result['cn_peak_bin']['center_cm']=float(x[j]-.5*DX)
        result['cn_peak_bin']['fluka_total']=float(aligned[j,0])
        result['cn_peak_bin']['fluka_other_protons']=float(aligned[j,3])
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    ax=axes[0]
    ax.plot(fx,y[:,0],'k--',label='FLUKA local total')
    ax.plot(fx,y[:,1],ls='--',color='#6a6a6a',label='FLUKA BEAMPART')
    ax.plot(x,a['total_material'],color='#007f86',label='Model total removal')
    ax.plot(x,a['primary_continuous'],color='#d46428',label='Model primary continuous')
    if ledger is not None:
        ax.plot(x-.01,ledger['net_removal']/DX,color='#9e1a75',ls=':',label='Model net removal (CN)')
    ax.set(xlim=(30,35),title='Peak-region absolute dose and removal')
    ax=axes[1]
    ax.plot(fx,y[:,3],'k--',label='FLUKA other-proton dose')
    ax.plot(fx,y[:,4],color='#777777',ls='--',label='FLUKA nonproton dose')
    ax.plot(x,a['secondary_material'],color='#007f86',label='Model secondary removal')
    ax.plot(x,a['primary_catastrophic'],color='#cf621d',label='Model primary catastrophic removal')
    if 'secondary_continuous' in a:
        ax.plot(x,a['secondary_continuous'],color='#9e1a75',ls=':',label='Model secondary continuous')
    ax.set(xlim=(0,40),title='Species deposition and model score partition')
    for ax in axes:
        ax.set(xlabel='Depth (cm)',ylabel='MeV/cm/incident proton');ax.grid(alpha=.3);ax.legend(fontsize=8)
    fig.savefig(out/'species_and_scoring.pdf');plt.close(fig)
    write(out/'species_and_scoring.json',result)
    return ref


def analyze_elastic(work,out,ref,off,on):
    spec_file=HISTORY/'spectra.csv'
    spectra=np.genfromtxt(spec_file,delimiter=',',names=True,dtype=None,encoding='ascii')
    ref_flux=spectra[(spectra['origin']=='FLUKA')&(spectra['tag']=='all')]
    crossing=np.genfromtxt(HISTORY/'crossing_totals.csv',delimiter=',',names=True)
    fgroups=np.genfromtxt(HISTORY/'crossing_groups.csv',delimiter=',',names=True,dtype=None,encoding='ascii')
    fgroups=fgroups[fgroups['tag']=='all']
    summary={}
    capture={}
    pmetrics=[]
    x=off['depth_cm']
    for label,a in [('elastic_off',off),('elastic_on',on)]:
        manifest=json.loads((work/'elastic'/label/'run_manifest.json').read_text())
        p=work/'elastic'/label/'primary_crossing_spectrum.csv'
        summary[label]={'ledger':json.loads((p.parent/'ledger_summary.json').read_text()),
                        'table_sha256':manifest['elastic_table_sha256'],'spectrum_sha256':digest(p)}
        capture[label]=np.genfromtxt(p,delimiter=',',names=True)
        for score,key in [('primary_continuous','beam_primary'),('last_total','total')]:
            y=a[score]; fx=ref['depth_cm'];f=ref[key]
            mae,rms=errors(y,np.interp(x,fx,f))
            maen,rmsn=errors(100*normalized(y),100*np.interp(x,fx,normalized(f)))
            pmetrics.append(dict(model=label,score=score,peak=float(y.max()),peak_depth_cm=float(x[y.argmax()]),
                                 reference_peak=float(f.max()),reference_peak_depth_cm=float(fx[f.argmax()]),
                                 abs_mae=mae,abs_rmse=rms,mae_pp=maen,rmse_pp=rmsn))
    table(out/'elastic_dose_metrics.csv',pmetrics)
    plateau=(x>=2)&(x<=20)
    norm_split={}
    for k in ('primary_continuous','last_total'):
        u=off[k];v=on[k];pu=u.max();pv=v.max()
        raw_term=100*(v-u)/pu
        peak_term=100*v*(1/pv-1/pu)
        np.testing.assert_allclose(raw_term+peak_term,100*(v/pv-u/pu),rtol=0,atol=2e-14)
        norm_split[k]=dict(interval_cm=[2,20],mean_off=float(u[plateau].mean()),
                           mean_on=float(v[plateau].mean()),
                           mean_normalized_change_pp=float((raw_term+peak_term)[plateau].mean()),
                           mean_unscaled_curve_effect_pp=float(raw_term[plateau].mean()),
                           mean_peak_denominator_effect_pp=float(peak_term[plateau].mean()))
    rows=[];spec_rows=[]
    for depth in PLANES:
        f=ref_flux[np.isclose(ref_flux['depth'],depth,rtol=0,atol=1e-10)]
        cf=crossing[np.isclose(crossing['depth'],depth,rtol=0,atol=1e-10)][0]
        fd=fgroups[np.isclose(fgroups['depth'],depth,rtol=0,atol=1e-10)][0]
        assert len(f)==500
        mass_f=f['density']*.518
        np.testing.assert_allclose(mass_f.sum(),cf['survival'],rtol=0,atol=1e-11)
        record=dict(depth_cm=depth,FLUKA_first_forward=float(cf['survival']),FLUKA_first_forward_SE=float(cf['survival_se']),
                    FLUKA_mean_energy_MeV=float(fd['mean']))
        cols=[np.full(500,depth),f['energy'],mass_f]
        for label,v in capture.items():
            b=v[np.isclose(v['depth_cm'],depth,rtol=0,atol=1e-10)]
            mid=(b['E_lo']+b['E_hi'])*.5
            np.testing.assert_allclose(mid,f['energy'],rtol=0,atol=1e-11)
            mass=b['number_current'];n=mass.sum()
            cols.append(mass)
            record[label+'_forward_current']=float(n)
            record[label+'_current_excess']=float(n-cf['survival'])
            record[label+'_mean_energy_MeV']=float(b['energy_current'].sum()/n)
            record[label+'_spectrum_bin_L1']=float(np.abs(mass-mass_f).sum())
            record[label+'_negative_bin_current']=float(np.minimum(mass,0).sum())
        i=int(round(depth/DX))-1
        p0=float(off['primary_continuous'][i]);p1=float(on['primary_continuous'][i])
        n0=record['elastic_off_forward_current'];n1=record['elastic_on_forward_current']
        population=(n1-n0)*(p0/n0)
        score_per_current=n1*(p1/n1-p0/n0)
        assert abs((p1-p0)-(population+score_per_current))<1e-12
        record.update(primary_continuous_off=p0,primary_continuous_on=p1,
                      algebraic_current_effect=population,algebraic_score_per_current_effect=score_per_current)
        rows.append(record)
        spec_rows.extend(np.column_stack(cols))
    table(out/'elastic_crossing_metrics.csv',rows)
    np.savetxt(out/'elastic_crossing_spectra.csv',spec_rows,delimiter=',',comments='',
               header='depth_cm,energy_mid_MeV,FLUKA_first_forward_bin,elastic_off_current_bin,elastic_on_current_bin')
    fig,axes=plt.subplots(2,2,figsize=(11.5,8),layout='constrained')
    for ax,key,fr,title in [(axes[0,0],'primary_continuous','beam_primary','Primary continuous vs FLUKA BEAMPART'),
                            (axes[0,1],'last_total','total','Total removal vs FLUKA local dose')]:
        ax.plot(ref['depth_cm'],ref[fr],'k--',label='FLUKA')
        ax.plot(x,off[key],color='#007f86',label='Elastic energy off');ax.plot(x,on[key],color='#c45321',label='Elastic energy on')
        ax.set(xlim=(30,35),xlabel='Depth (cm)',ylabel='MeV/cm/incident proton',title=title)
    ax=axes[1,0]; z=np.array(PLANES)
    ax.errorbar(z,[r['FLUKA_first_forward'] for r in rows],yerr=[r['FLUKA_first_forward_SE'] for r in rows],
                color='black',marker='o',mfc='white',ms=4,ls='--',label='FLUKA first forward')
    for label,color in [('elastic_off','#007f86'),('elastic_on','#c45321')]:
        ax.plot(z,[r[label+'_forward_current'] for r in rows],color=color,marker='.',label=label.replace('_',' '))
    ax.set(xlim=(28,34.1),xlabel='Depth (cm)',ylabel='Protons per incident',title='Primary crossing and current (E ≥ 1 MeV)')
    ax=axes[1,1];s=np.asarray(spec_rows);v=s[np.isclose(s[:,0],32.56,rtol=0,atol=1e-10)]
    for j,c,label in [(2,'black','FLUKA first forward'),(3,'#007f86','Elastic energy off'),(4,'#c45321','Elastic energy on')]:
        ax.step(v[:,1],v[:,j]/.518,color=c,label=label,where='mid')
    ax.set(xlim=(1,35),xlabel='Proton energy (MeV)',ylabel='Crossing/current per MeV per incident',title='Primary energy spectrum at 32.56 cm')
    for ax in axes.flat:ax.grid(alpha=.3);ax.legend(fontsize=8)
    fig.savefig(out/'elastic_transport.pdf');plt.close(fig)
    roff=summary['elastic_off']['ledger']['integrated'];ron=summary['elastic_on']['ledger']['integrated']
    summary.update(metrics=pmetrics,normalization_plateau_split=norm_split,crossings=rows,FLUKA_crossing_sha256=digest(HISTORY/'crossing_totals.csv'),
                   FLUKA_spectrum_sha256=digest(spec_file),
                   integrated_change={k:ron[k]-roff[k] for k in ron},
                   limit='First-forward FLUKA original-proton counts and projected forward current are related but different. Energy-only nuclear elastic remap uses existing angles and no recoil deposition, so total is a removal diagnostic.')
    write(out/'elastic_summary.json',summary)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path);ap.add_argument('--species-only',action='store_true')
    args=ap.parse_args();work=args.work.resolve()
    out=work/('species_initial' if args.species_only else 'analysis');out.mkdir(exist_ok=True)
    off=read_dose(BASE/'new_T' if args.species_only else work/'elastic/elastic_off')
    ref=analyze_species(work,out,off,args.species_only)
    if not args.species_only:analyze_elastic(work,out,ref,off,read_dose(work/'elastic/elastic_on'))
    print(out)


if __name__=='__main__':main()
