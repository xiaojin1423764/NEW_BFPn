#!/usr/bin/env python3
"""Compare the fixed-rate source-spectrum replay to previous IDD and FLUKA."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_water230_full_fine_t import ROOT, digest, write

BASE = ROOT/'results/water230-two-controls-20261215'
DX = .02


def data(folder):
    status = json.loads((folder/'status.json').read_text())
    assert status['complete'] and status['steps'] == 2000
    for name,sha in status['output_sha256'].items():
        assert digest(folder/name) == sha, name
    d,p,e = [np.genfromtxt(folder/n,delimiter=',',names=True) for n in
             ('dose_components_audit.csv','secondary_score_partition.csv','binned_ledger.csv')]
    np.testing.assert_array_equal(d['depth_cm'],p['depth_cm'])
    np.testing.assert_array_equal(d['depth_cm'],e['depth_cm'])
    return dict(depth_cm=d['depth_cm']-DX/2,primary=d['primary_continuous'],
                primary_catastrophic=d['primary_material']-d['primary_continuous'],
                secondary=p['secondary_material'],secondary_continuous=p['secondary_continuous'],
                total=d['last_total'],cn_source=e['source_injection']/DX,cn_net=e['net_removal']/DX)


def metrics(x,y,f):
    k = np.argmax(y)
    window = (x>=30)&(x<35)
    dif = y-f
    nd = 100*(np.maximum(y,0)/np.max(y)-np.maximum(f,0)/np.max(f))
    return dict(peak=float(y[k]),peak_depth_center_cm=float(x[k]),area=float(y.sum()*DX),
                area_30_to_35=float(y[window].sum()*DX), abs_mae=float(np.abs(dif).mean()),
                abs_rmse=float(np.sqrt(np.mean(dif**2))),norm_mae_pp=float(np.abs(nd).mean()),
                norm_rmse_pp=float(np.sqrt(np.mean(nd**2))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--name',default='fixed_rate')
    a=p.parse_args();work=a.work;out=work/'analysis'
    before=data(BASE/'elastic/elastic_on'); after=data(work/a.name)
    ref=np.genfromtxt(BASE/'fluka_species/species.csv',delimiter=',',names=True)
    assert len(ref)==4000
    f={k:ref[k].reshape(2000,2).mean(axis=1) for k in ('depth_cm','beam_primary','other_protons','nonprotons','total')}
    x=before['depth_cm']
    np.testing.assert_allclose(x,f['depth_cm'],rtol=0,atol=1e-11)
    np.testing.assert_array_equal(before['primary'],after['primary'])
    np.testing.assert_array_equal(before['primary_catastrophic'],after['primary_catastrophic'])
    angular = [np.genfromtxt(folder/'secondary_kernel_audit.csv',delimiter=',',names=True)
               for folder in (BASE/'elastic/elastic_on',work/a.name)]
    for field in ('angular_row_probability_min','angular_row_probability_max','p2_target_m2_deg2',
                  'p2_discrete_m2_deg2','p2_subcell_rows'):
        np.testing.assert_array_equal(angular[0][field],angular[1][field])
    compare={'primary':'beam_primary','secondary':'other_protons','secondary_continuous':'other_protons','total':'total','cn_net':'total'}
    all_data=[('old_P1',before),('new_P1',after)]
    peak=int(np.argmax(before['total']))
    cuts={}
    for label,idx in [('at_baseline_model_total_peak',peak),('at_new_model_total_peak',int(np.argmax(after['total']))),
                      ('at_fluka_total_peak',int(np.argmax(f['total'])))]:
        cuts[label]=dict(center_cm=float(x[idx]),end_cm=float(x[idx]+DX/2),
            **{name:{k:float(y[idx]) for k,y in dd.items()} for name,dd in [*all_data,('FLUKA',f)]})
    write(out/f'idd_{a.name}_metrics.json',dict(
        old_P1={k:metrics(x,before[k],f[v]) for k,v in compare.items()},
        new_P1={k:metrics(x,after[k],f[v]) for k,v in compare.items()},
        fluka={k:metrics(x,y,y) for k,y in f.items() if k!='depth_cm'}, cuts=cuts,
        source_injection_energy={n:float(d['cn_source'].sum()*DX) for n,d in all_data},
        note='Model total is energy removal; CN net removes internal source injection from the removal tally, and still is not a complete local deposition estimator. FLUKA rebinned by mean of adjacent 0.01 cm bins.'))
    outdata={f'{n}_{k}':y for n,d in [*all_data,('FLUKA',f)] for k,y in d.items() if k!='depth_cm'}
    np.savetxt(out/f'idd_{a.name}.csv',np.column_stack([x,*outdata.values()]),delimiter=',',comments='',
               header=','.join(['depth_center_cm',*outdata]),fmt='%.15g')
    fig,axes=plt.subplots(2,2,figsize=(11,7.6),layout='constrained')
    for ax,lim in zip(axes[0],[(0,40),(30,35)]):
        ax.plot(x,f['total'],'k--',label='FLUKA local deposition',linewidth=1.5)
        ax.plot(x,before['total'],color='#d76625',label='Old P1: total removal')
        ax.plot(x,after['total'],color='#007f86',label='FLUKA P1: total removal')
        ax.plot(x,after['primary'],':',color='#626262',label='Primary continuous (both)')
        ax.set(xlim=lim,title='Total IDD' if lim[0]==0 else 'Bragg peak (absolute scale)')
    ax=axes[1,0]
    ax.plot(x,f['other_protons'],'k--',label='FLUKA other-proton deposition')
    ax.plot(x,before['secondary'],color='#d76625',label='Old P1: secondary removal')
    ax.plot(x,after['secondary'],color='#007f86',label='FLUKA P1: secondary removal')
    ax.plot(x,after['secondary_continuous'],':',color='#007f86',label='FLUKA P1: secondary continuous')
    ax.set(xlim=(0,40),title='Secondary contribution across the slab')
    ax=axes[1,1]
    ax.plot(x,after['primary_catastrophic'],color='#6e3588',label='Primary catastrophic removal (both)')
    ax.plot(x,before['cn_source'],color='#d76625',label='Old P1: source injection')
    ax.plot(x,after['cn_source'],color='#007f86',label='FLUKA P1: source injection')
    ax.set(xlim=(0,40),title='Removal and source energy are separate quantities')
    for ax in axes.ravel():
        ax.set(xlabel='Depth bin center (cm)',ylabel='MeV/cm per incident proton');ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.savefig(out/f'idd_{a.name}.pdf');plt.close(fig)


if __name__=='__main__':
    main()
