#!/usr/bin/env python3
"""Compare the completed Water230 joint-source transport with the controls and FLUKA."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_water230_source_lineage import EMIN, read
from compare_water230_lineage_idd import BASE, DX, data, metrics
from run_water230_full_fine_t import ROOT, write

LINEAGE=ROOT/'results/water230-source-lineage-20261215'
TAGS=('all','cutoff','backward','outside_chart','transported')
LABELS={'baseline':'Locked baseline','spectrum_only':'Measured energy spectrum only',
        'joint':'Measured joint source','FLUKA':'FLUKA local deposition'}
COLORS={'baseline':'#bd5a2d','spectrum_only':'#3c739d','joint':'#00806b','FLUKA':'#222222'}


def load(path):
    return np.genfromtxt(path,delimiter=',',names=True)


def direct_births(edges):
    summaries=[]
    for folder in sorted((LINEAGE/'events').iterdir()):
        if not (folder/'manifest.json').exists():
            continue
        r,meta,event,_=read(folder)
        r=r[(r[:,2]==101)&(r[:,7]==2)]
        x=event[r[:,1].astype(int)-1,6]
        assert np.all((x>=edges[0])&(x<=edges[-1]))
        low=r[:,4]<EMIN
        forward=r[:,11]>0
        in_chart=forward&(np.abs(r[:,9])<=r[:,11])&(np.abs(r[:,10])<=r[:,11])
        subsets=[np.ones(len(r),dtype=bool),low,(~low)&(~forward),
                 (~low)&forward&(~in_chart),(~low)&in_chart]
        scores={}
        for tag,mask in zip(TAGS,subsets):
            for suffix,weight in [('N',r[:,6]),('E',r[:,6]*r[:,4])]:
                scores[f'{tag}_{suffix}']=np.histogram(x[mask],edges,weights=weight[mask])[0]/meta['histories']
        summaries.append(scores)
    assert len(summaries)==3
    return {k:np.mean([d[k] for d in summaries],axis=0) for k in summaries[0]}


def curve(ax,x,y,n,label=None,**extra):
    ax.plot(x,y,label=label or LABELS[n],color=COLORS[n],
            linestyle='--' if n=='FLUKA' else '-',linewidth=1.4,**extra)


def idd_plots(out,x,all_data,f,prompt):
    fig,axes=plt.subplots(2,2,figsize=(11.5,8),layout='constrained')
    for ax,lim in zip(axes[0],[(0,40),(30,35)]):
        curve(ax,x,f['total'],'FLUKA')
        for n,d in all_data.items():
            curve(ax,x,d['total'],n)
        ax.set(xlim=lim,title='Total IDD: model removal vs FLUKA local dose' if lim[0]==0 else 'Bragg peak on the absolute scale')
    ax=axes[1,0]
    curve(ax,x,f['other_protons'],'FLUKA','FLUKA other-proton deposition')
    for n,d in all_data.items():
        curve(ax,x,d['secondary'],n)
    ax.set(xlim=(0,40),title='Secondary removal vs other-proton dose')
    ax=axes[1,1]
    j=all_data['joint']
    curve(ax,x,f['total'],'FLUKA','FLUKA full local dose')
    curve(ax,x,j['partial_deposition'],'joint','Primary + secondary continuous + prompt recoil')
    ax.plot(x,j['primary'],':',color='#777777',label='Primary continuous only')
    ax.plot(x,prompt,color='#9a5d8a',label='Measured primary-101 prompt recoil')
    ax.set(xlim=(0,40),title='Partial local-dose diagnostic (channels omitted)')
    for ax in axes.ravel():
        ax.set(xlabel='Depth bin center (cm)',ylabel='MeV/cm per incident proton')
        ax.grid(alpha=.22);ax.legend(fontsize=7)
    fig.savefig(out/'idd_joint_source.pdf')
    fig.savefig(out/'idd_joint_source.png',dpi=150)
    plt.close(fig)


def birth_plot(out,edges,solver,events):
    fig,axes=plt.subplots(2,1,figsize=(9,7.7),layout='constrained',sharex=True)
    for ax,suffix,unit in ((axes[0],'N','Protons/cm per incident proton'),
                           (axes[1],'E','MeV/cm per incident proton')):
        for tag,label,color in [('all','All angles','#226096'),('transported','Retained for transport','#007f70'),
                                 ('outside_chart','Forward outside chart','#ba512f'),('backward','Backward','#79548b'),
                                 ('cutoff','Below 1 MeV','#777777')]:
            k=f'{tag}_{suffix}'
            ax.stairs(solver[k]/np.diff(edges),edges,color=color,label=label)
            ax.stairs(events[k]/np.diff(edges),edges,color=color,linestyle=':',linewidth=1.0)
        ax.set(ylabel=unit,xlim=(0,40));ax.grid(alpha=.22)
    axes[0].set(title='Primary code-101 births: reconstructed source (solid), direct event tally (dotted)')
    axes[0].legend(fontsize=8,ncol=3)
    axes[-1].set(xlabel='Depth (cm)')
    fig.savefig(out/'birth_budget.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    args=parser.parse_args()
    work=args.work.resolve()
    out=work/'analysis'
    out.mkdir(exist_ok=True)
    all_data={'baseline':data(BASE/'elastic/elastic_on'),
              'spectrum_only':data(LINEAGE/'fixed_rate'),'joint':data(work/'full')}
    species=BASE/'fluka_species'
    ref=load(species/'species.csv')
    f={k:ref[k].reshape(2000,2).mean(axis=1) for k in ('depth_cm','beam_primary','other_protons','nonprotons','total')}
    seed_dose=np.load(species/'seed_scores_MeV_per_cm.npy')
    assert seed_dose.shape==(3,4000,5)
    seed_dose=seed_dose.reshape(3,2000,2,5).mean(axis=2)
    channels=('total','beam_primary','all_protons','other_protons','nonprotons')
    for i,k in enumerate(channels):
        if k in f:
            np.testing.assert_allclose(f[k],seed_dose[:,:,i].mean(axis=0),atol=1e-14,rtol=0)
    seed_total=seed_dose[:,:,0]
    total_se=seed_total.std(axis=0,ddof=1)/np.sqrt(seed_total.shape[0])
    x=all_data['joint']['depth_cm']
    np.testing.assert_allclose(x,f['depth_cm'],atol=1e-11,rtol=0)
    edges=np.arange(81)*.5
    rc=load(LINEAGE/'analysis/prompt_recoil_depth.csv')
    np.testing.assert_allclose(rc['depth_center_cm'],(edges[:-1]+edges[1:])/2,atol=1e-11,rtol=0)
    prompt=np.repeat(rc['local_prompt_mev_cm'],25)
    comparisons={'primary':'beam_primary','secondary':'other_protons',
        'secondary_continuous':'other_protons','total':'total','cn_net':'total','partial_deposition':'total'}
    for n,d in all_data.items():
        np.testing.assert_array_equal(x,d['depth_cm'])
        np.testing.assert_array_equal(d['primary'],all_data['baseline']['primary'])
        np.testing.assert_array_equal(d['primary_catastrophic'],all_data['baseline']['primary_catastrophic'])
        d['partial_deposition']=d['primary']+d['secondary_continuous']+prompt
    birth=load(work/'full/joint_birth_ledger.csv')
    events=direct_births(edges)
    solver={k:(birth[k]*birth['dx_cm']).reshape(80,50).sum(axis=1) for k in events}
    ws={k:float(solver[k].sum()) for k in solver}
    we={k:float(events[k].sum()) for k in events}
    recoil=json.loads((LINEAGE/'analysis/recoil_and_generation_crosscheck.json').read_text())
    np.testing.assert_allclose(we['all_E'],recoil['new_proton_birth_kinetic_MeV_per_incident'],rtol=1e-10)
    np.testing.assert_allclose(prompt.sum()*DX,recoil['prompt_total_MeV_per_incident'],rtol=1e-10)
    curves=dict(all_data,FLUKA=f)
    cuts={}
    for n,d in curves.items():
        idx=int(np.argmax(d['total']))
        cuts[f'at_{n}_peak']=dict(center_cm=float(x[idx]),FLUKA_total_SE=float(total_se[idx]),
            curves={q:{k:float(v[idx]) for k,v in dd.items() if k!='depth_cm'} for q,dd in curves.items()})
    results={n:{k:metrics(x,d[k],f[v]) for k,v in comparisons.items()} for n,d in all_data.items()}
    write(out/'joint_source_metrics.json',dict(curves=results,
        FLUKA={k:metrics(x,v,v) for k,v in f.items() if k!='depth_cm'},cuts=cuts,
        FLUKA_total_seed_peaks=seed_total.max(axis=1).tolist(),
        counts_note='SE uses the means of three independently scored seed realizations after rebinning each one.',
        entries=dict(solver=ws,direct_FLUKA_events=we),
        integrated_source_energy={n:float(d['cn_source'].sum()*DX) for n,d in all_data.items()},
        note='Total is the existing model energy-removal score, compared descriptively against FLUKA local deposition in identical depth bins. Partial deposition adds continuous terms and independently recorded prompt recoil, leaving out other channels. The event tally is a source check against the input events, not an independent validation.'))
    flat={f'{n}_{k}':v for n,d in curves.items() for k,v in d.items() if k!='depth_cm'}
    np.savetxt(out/'idd_joint_source.csv',np.column_stack([x,prompt,total_se,*flat.values()]),delimiter=',',comments='',
        header=','.join(['depth_center_cm','prompt_recoil','FLUKA_total_SE',*flat]),fmt='%.15g')
    np.savetxt(out/'birth_budget.csv',np.column_stack([edges[:-1],edges[1:],*solver.values(),*events.values()]),
        delimiter=',',comments='',header=','.join(['depth_lo_cm','depth_hi_cm',
            *[f'solver_{k}' for k in solver],*[f'direct_FLUKA_{k}' for k in events]]),fmt='%.15g')
    idd_plots(out,x,all_data,f,prompt)
    birth_plot(out,edges,solver,events)
    for n,d in results.items():
        m=d['total']
        print(f'{n}: peak {m["peak"]:.6f} at {m["peak_depth_center_cm"]:.2f} cm; '
              f'MAE/RMSE {m["abs_mae"]:.6f}/{m["abs_rmse"]:.6f}; '
              f'secondary integral {d["secondary"]["area"]:.6f}',flush=True)


if __name__=='__main__':
    main()
