#!/usr/bin/env python3
"""Compare Water230 secondary dose restricted to the joint source's birth cohort."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from compare_water230_lineage_idd import DX, data, metrics
from run_water230_chart_deposition import SEEDS
from run_water230_full_fine_t import ROOT, digest, write

JOINT=ROOT/'results/water230-joint-source-20261215/full'
CONTROL=ROOT/'results/water230-source-lineage-20261215/fixed_rate'
EXCLUDED=('backward','outside_chart','cutoff','other_protons_unmatched')
NAMES={'chart':'FLUKA matched birth cohort','outside_chart':'Forward, outside chart',
       'backward':'Backward birth','cutoff':'Birth below 1 MeV',
       'other_protons_unmatched':'Other proton origins'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    a=p.parse_args()
    work=a.work.resolve()
    out=work/'analysis'
    out.mkdir(exist_ok=True)
    sets=[]
    for seed in SEEDS:
        r=work/'full'/str(seed)
        status=json.loads((r/'status.json').read_text())
        assert status['seed']==seed and status['histories']==200000
        assert status['dose_sha256']==digest(r/'dose.csv') and status['original_track_log_identical']
        sets.append(np.genfromtxt(r/'dose.csv',delimiter=',',names=True))
    keys=sets[0].dtype.names
    seeds={k:np.array([d[k].reshape(2000,2).mean(axis=1) for d in sets]) for k in keys}
    f={k:c.mean(axis=0) for k,c in seeds.items()}
    se={k:c.std(axis=0,ddof=1)/np.sqrt(len(sets)) for k,c in seeds.items() if k!='depth_cm'}
    model=data(JOINT)
    old=data(CONTROL)
    x=f['depth_cm']
    np.testing.assert_allclose(x,model['depth_cm'],atol=1e-11,rtol=0)
    np.testing.assert_array_equal(model['depth_cm'],old['depth_cm'])
    matched_gap=f['chart']-model['secondary_continuous']
    total_gap=f['other_protons']-model['secondary_continuous']
    outside=sum(f[k] for k in EXCLUDED[:3])
    different=f['other_protons_unmatched']
    split_error=np.abs(total_gap-matched_gap-outside-different)
    assert np.all(split_error<=4e-9+3e-7*(f['all_protons']+f['primary101']))
    def integral(y):
        return float(DX*np.sum(y))
    def with_se(y):
        areas=DX*y.sum(axis=1)
        return {'integral':float(np.mean(areas)),'SE':float(np.std(areas,ddof=1)/np.sqrt(len(areas)))}
    peak=np.argmin(np.abs(x-32.53))
    stats=dict(histories=600000,
        FLUKA={k:with_se(y) for k,y in seeds.items() if k!='depth_cm'},
        model_secondary_continuous=integral(model['secondary_continuous']),
        model_secondary_removal=integral(model['secondary']),
        spectrum_only_continuous=integral(old['secondary_continuous']),
        mismatch_integral=dict(all_other_minus_model=integral(total_gap),
            matched_minus_model=integral(matched_gap),angle_or_birth_energy_excluded=integral(outside),
            different_provenance=integral(different)),
        metrics={k:metrics(x,y,f[ref]) for k,y,ref in (
            ('joint_continuous_vs_matched',model['secondary_continuous'],'chart'),
            ('joint_continuous_vs_all_other',model['secondary_continuous'],'other_protons'),
            ('joint_removal_vs_matched',model['secondary'],'chart'))},
        peak_bin=dict(x_cm=float(x[peak]),model_continuous=float(model['secondary_continuous'][peak]),
            matched_FLUKA=float(f['chart'][peak]),matched_FLUKA_SE=float(se['chart'][peak]),
            all_other_FLUKA=float(f['other_protons'][peak]),
            FLUKA_cohorts={n:float(f[n][peak]) for n in EXCLUDED}),
        notes='FLUKA protons are selected by their birth class; later directions and transport down to rest are unrestricted. The model continuous score omits catastrophic kinetic removal. Both scores exclude nonproton deposition. Origin and angle categories are mutually exclusive.')
    write(out/'chart_deposition_metrics.json',stats)
    flat={**{f'FLUKA_{k}':y for k,y in f.items() if k!='depth_cm'},
        **{f'FLUKA_{k}_SE':y for k,y in se.items()},'model_secondary_continuous':model['secondary_continuous'],
        'model_secondary_removal':model['secondary'],'spectrum_only_continuous':old['secondary_continuous'],
        'fluka_all_minus_model':total_gap,'fluka_matched_minus_model':matched_gap}
    np.savetxt(out/'chart_deposition.csv',np.column_stack([x,*flat.values()]),delimiter=',',comments='',
        header=','.join(['depth_center_cm',*flat]),fmt='%.13g')
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.5),layout='constrained')
    for ax,lim in zip(axes[0],((0,40),(30,35))):
        ax.plot(x,f['other_protons'],'k--',label='FLUKA all other protons')
        ax.plot(x,f['chart'],color='#007489',label=NAMES['chart'])
        ax.fill_between(x,f['chart']-se['chart'],f['chart']+se['chart'],color='#007489',alpha=.17,linewidth=0)
        ax.plot(x,model['secondary_continuous'],color='#a34917',label='Joint model continuous')
        ax.set(xlim=lim,title='Proton deposition by matched birth cohort' if lim[0]==0 else 'Around the primary Bragg peak')
    ax=axes[1,0]
    for k in EXCLUDED:
        ax.plot(x,f[k],label=NAMES[k])
    ax.set(xlim=(0,40),title='FLUKA deposition from omitted cohorts')
    ax=axes[1,1]
    for y,label in [(total_gap,'All other protons − joint model'),(matched_gap,'Matched cohort − joint model'),
                    (outside,'Omitted by birth angle or energy'),(different,'Other proton origins')]:
        ax.plot(x,y,label=label)
    ax.axhline(0,color='#777777',linewidth=.6)
    ax.set(xlim=(0,40),title='Decomposition of the all-proton discrepancy')
    for ax in axes.ravel():
        ax.set(xlabel='Depth bin center (cm)',ylabel='MeV/cm per incident proton')
        ax.grid(alpha=.24);ax.legend(fontsize=7.5)
    fig.savefig(out/'chart_deposition.pdf')
    fig.savefig(out/'chart_deposition.png',dpi=150)
    plt.close(fig)
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
