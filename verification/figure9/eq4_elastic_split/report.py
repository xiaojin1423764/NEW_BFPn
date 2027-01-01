#!/usr/bin/env python3
"""Summarize the matched Water230 elastic split control and draw its curves."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run import FIG9, REFERENCE, RESULTS, WORK
sys.path.insert(0, str(FIG9))
from report_water230_primary_angle21_phase import fluka


def read(path):
    return np.genfromtxt(path, delimiter=',', names=True)


def budgets(path):
    e, t = [read(path/x) for x in ('cn_number_ledger.csv','transport_number_ledger.csv')]
    np.testing.assert_allclose(e['number_new'][::2],t['before'],rtol=0,atol=4e-13)
    np.testing.assert_allclose(e['number_old'][1::2],t['after_transverse2'],rtol=0,atol=4e-13)
    cur=np.r_[e['number_old'][0],e['number_new'][1::2]]
    out={k:e[k].reshape(-1,2).sum(1) for k in ('inelastic','stopping','straggling_boundary')}
    out['lateral']=(t['before']-t['after_transverse1'])+(t['after_angle']-t['after_transverse2'])
    out['angle']=t['after_transverse1']-t['after_angle']
    np.testing.assert_allclose(-np.diff(cur),sum(out.values()),rtol=0,atol=4e-13)
    src=path/'eq4_split_leakage.csv'
    if src.exists():
        losses=read(src)
        keys=('forward_outside','backward','small_angle_boundary')
        np.testing.assert_allclose(out['angle'],sum(losses[k] for k in keys),rtol=0,atol=1e-12)
        out.update({k:losses[k] for k in keys})
    return cur,out


def phase(path, x, current):
    uv=-1+np.arange(1,12)*2/12
    slope=uv[:,None]**2+uv[None,:]**2
    yz=np.ones(15);yz[[0,-1]]=.5
    w=yz[:,None,None,None]*yz[None,:,None,None]*(1+slope)**-1.5*(8/14)**2*(2/12)**2*.518
    k=round(x/.02)
    g=np.memmap(path/f'primary_phase_step{k}.bin',mode='r',dtype=np.float64,shape=(500,15,15,11,11))
    per_angle=(g.sum(axis=0)*w).sum(axis=(0,1))
    np.testing.assert_allclose(per_angle.sum(),current[k],atol=4e-13,rtol=0)
    return np.degrees(np.arctan(np.sqrt(slope))).ravel(),(per_angle/per_angle.sum()).ravel()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('tag');a=p.parse_args()
    run=WORK/a.tag;assert (run/'complete').is_file()
    r0,b0=budgets(REFERENCE);r1,b1=budgets(run)
    archived=Path(json.loads((REFERENCE/'run_manifest.json').read_text())['archive'])
    original=read(archived.parent/'analysis/water230_11x11_full_sigma101_paper_T_matched_integral_idd.csv')
    new=np.loadtxt(run/'idd_output.txt'); x=original['depth_cm'][:len(new)]
    np.testing.assert_allclose(new[:,0]-.01,x,rtol=0,atol=2e-11)
    dose=[original['FLUKA_primary'][:len(new)],original['GPU_primary_continuous'][:len(new)],new[:,1]]
    current=[r0,r1]
    models=('FLUKA','GPU original Eq. (4)','GPU split Eq. (4)')
    colors=('#222222','#3567a4','#c15537')
    summary={'dose':{},'crossings':[],'budget_pp_of_incident':{},'angle_tail':[]}
    fig,axs=plt.subplots(3,2,figsize=(12,10),layout='constrained')
    def metrics(y):
        d=(np.maximum(y,0)/y.max()-np.maximum(dose[0],0)/dose[0].max())*100
        all_ranges={}
        for key,mask in [('0_to_34_cm',x<34),('28_to_34_cm',x>=28),('plateau_0p5_to_6_cm',(x>=.5)&(x<6))]:
            all_ranges[key]=dict(MAE_pp=float(np.mean(np.abs(d[mask]))),RMSE_pp=float(np.sqrt(np.mean(d[mask]**2))))
        return dict(peak=float(y.max()),peak_depth_cm=float(x[np.argmax(y)]),peak_bias_percent=float(100*(y.max()/dose[0].max()-1)),**all_ranges)
    for j,(label,y,color) in enumerate(zip(models,dose,colors)):
        summary['dose'][label]=metrics(y)
        style='--' if j==0 else '-'
        axs[0,0].plot(x,y,style,color=color,label=label)
        axs[0,1].plot(x,100*y/y.max(),style,color=color,label=label)
    axs[0,0].set(ylabel='Primary IDD (MeV/cm per proton)',xlabel='Depth (cm)')
    axs[0,1].set(ylabel='Primary IDD (% of own peak)',xlabel='Depth (cm)')
    controls=RESULTS/'cuboid-primary-crossings-20261227'
    with (controls/'crossings.csv').open() as f:
        crossing=[r for r in csv.DictReader(f) if r['case']=='water230' and float(r['depth_cm'])<=new[-1,0]+1e-10]
    for ref in crossing:
        z=float(ref['depth_cm']);i=round(z/.02);c=float(ref['fluka'])
        np.testing.assert_allclose(r0[i],float(ref['gpu']),atol=4e-13,rtol=0)
        summary['crossings'].append(dict(depth_cm=z,FLUKA=c,original=float(r0[i]),split=float(r1[i])))
    for j,r in enumerate(current,1):
        zz=np.array([v['depth_cm'] for v in summary['crossings']]);err=np.array([100*(r[round(z/.02)]-v['FLUKA']) for z,v in zip(zz,summary['crossings'])]);
        axs[1,0].plot(zz,err,'o-',ms=3,color=colors[j],label=models[j])
    axs[1,0].set(xlabel='Depth (cm)',ylabel='Excess primary crossings (pp of incident)')
    for j,b in enumerate((b0,b1),1):
        z=.02*np.arange(1,len(b['lateral'])+1)
        axs[1,1].plot(z,100*np.cumsum(b['lateral']),color=colors[j],label=models[j])
    axs[1,1].set(xlabel='Depth (cm)',ylabel='Cumulative transverse loss (pp of incident)')
    with (controls/'interval_number_budget.csv').open() as f:
        intervals=[r for r in csv.DictReader(f) if r['case']=='water230']
    for aa,bb in [(0,28),(6,20),(28,32.56),(0,34)]:
        ref=[r for r in intervals if float(r['start_cm'])>=aa and float(r['end_cm'])<=bb]
        sl=slice(round(aa/.02),round(bb/.02));vals={}
        for key in ('inelastic','stopping','lateral','angle','forward_outside','backward','small_angle_boundary'):
            col='FLUKA_'+('escape' if key=='lateral' else key)+'_pp'
            vals[key]={models[0]:sum(float(r[col]) for r in ref)} if col in ref[0] else {}
            for label,b in zip(models[1:],(b0,b1)):
                if key in b: vals[key][label]=float(b[key][sl].sum()*100)
        summary['budget_pp_of_incident'][f'{aa:g}_to_{bb:g}_cm']=vals
    d,escape=fluka()
    axs[1,1].scatter([28],[summary['budget_pp_of_incident']['0_to_28_cm']['lateral']['FLUKA']],marker='x',c='k',label='FLUKA at 28 cm')
    phasebase=RESULTS/'cuboid-primary-phase-20261227/water230/gpu'
    for z,ax in zip((6,20),axs[2]):
        f=d[z];theta=np.degrees(np.arctan(np.hypot(f[:,8],f[:,9])/f[:,5]));w=np.ones(len(theta))/len(theta)
        phased=[(theta,w),phase(phasebase,z,r0),phase(run,z,r1)]
        for (angle,prob),label,color in zip(phased,models,colors):
            a=np.arange(0.,36.01,.25)
            ax.plot(a,[(prob*(angle>k)).sum() for k in a],color=color,label=label)
            summary['angle_tail'].append(dict(depth_cm=z,model=label,**{f'fraction_gt_{k}deg':float((prob*(angle>k)).sum()) for k in (14,20,25,30)}))
        ax.set(xlabel='Angle from beam axis (degree)',ylabel='Fraction above angle',yscale='log',ylim=(1e-5,1),title=f'Forward crossings at {z} cm')
    for ax in axs.flat:ax.grid(alpha=.23);ax.legend(fontsize=8)
    fig.suptitle('Water230 · primary only · paper T(E) · no recoil jump · same screened Rutherford kernel')
    fig.savefig(run/'water230_eq4_split_comparison.pdf')
    np.savetxt(run/'primary_idd_comparison.csv',np.column_stack((x,*dose)),delimiter=',',comments='',header='depth_cm,FLUKA,original_eq4,split_eq4')
    (run/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(run/'comparison.json')

if __name__=='__main__':main()
