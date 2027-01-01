"""Compare cuboid primary number current with FLUKA first forward crossings (E >= 1 MeV)."""
import csv
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from audit_cuboid_primary_crossings import ARCHIVE, N, PLANES, ROOT, SEEDS, WORK, read


def raw(case, seed, hist_count):
    if case=='water230':
        out=ROOT/'primary_history_attribution'/f'n200000_s{seed}'
        prefix=out/'attribution001_'
    else:
        out=WORK/case/f'fluka-{seed}'
        assert (out/'validated').exists()
        prefix=out/'audit001_'
    f=np.loadtxt(str(prefix)+'PRIMARY_CROSSINGS.csv',delimiter=',',skiprows=1,usecols=(0,1,2,3,4,5,6,7,11))
    assert np.all((f[:,4]==1)&(f[:,5]>0)&(f[:,6]==1)&(f[:,7]==1)&(f[:,8]==0))
    assert np.all((f[:,0]>=1)&(f[:,0]<=hist_count))
    k=(f[:,0].astype(int)-1)*len(PLANES[case])+f[:,1].astype(int)-1
    f=f[np.unique(k,return_index=True)[1]]
    h=read(str(prefix)+'HISTORY.csv')
    np.testing.assert_array_equal(h['history'],np.arange(1,hist_count+1))
    return f,h


THRESHOLD_GROUPS = (0, 8, 18, 37)


def reference(case):
    seeds, n=((1231307,2231307),200000) if case=='water230' else (SEEDS,N)
    losses=[]; numbers=[]; threshold_numbers=[]
    with ThreadPoolExecutor(2) as pool:
        data=list(pool.map(lambda s:raw(case,s,n),seeds))
    for cross,hist in data:
        a=np.ones(n,bool)
        fates=hist['fate']
        per_seed=[];counts=[]; thresholds=[]
        for x in PLANES[case]:
            v=cross[np.isclose(cross[:,2],x,atol=1e-10,rtol=0)]
            thresholds.append([np.count_nonzero(v[:,3]>=1+g*.518)/n for g in THRESHOLD_GROUPS])
            ids=v[:,0].astype(int)-1
            at=np.zeros(n,bool);at[ids[v[:,3]>=1.]]=True
            reach=np.zeros(n,bool);reach[ids]=True
            absent=a&~at
            terminal=absent&~reach&(hist['max_z_cm']<x)
            i=terminal&(fates==101); e=terminal&np.isin(fates,[14,900]); stop=terminal&(fates==12)
            low=absent&reach
            reentry=at&~a
            remainder=absent&~(i|e|stop|low)
            row=dict(inelastic=i.sum()/n, escape=e.sum()/n, stopping=(stop.sum()+low.sum())/n,
                     other=(remainder.sum()-reentry.sum())/n, total=(a.sum()-at.sum())/n,
                     stopped_after_elastic=(stop&(hist['fate_elastic100']>0)).sum()/n)
            assert abs(sum(row[k] for k in ('inelastic','escape','stopping','other'))-row['total'])<3e-16
            per_seed.append(row); counts.append(at.sum()/n);a=at
        numbers.append(counts);losses.append(per_seed);threshold_numbers.append(thresholds)
    pooled=[{k:.5*(a[k]+b[k]) for k in a} for a,b in zip(*losses)]
    return np.array(numbers), pooled, np.mean(threshold_numbers,axis=0)


def gpu_numbers(case):
    out=WORK/case/'gpu'
    complete=(out/'validated').exists()
    if not complete and case!='water230': return None,None,None
    spectrum=read((out if complete else ARCHIVE[case])/'primary_crossing_spectrum.csv')
    def current(x,min_group=0):
        mask=np.isclose(spectrum['depth_cm'],x,atol=1e-10,rtol=0)
        assert mask.sum()==500
        return spectrum['number_current'][mask&(spectrum['group']>=min_group)].sum()
    numbers=np.array([current(x) for x in PLANES[case]])
    thresholds=np.array([[current(x,g) for g in THRESHOLD_GROUPS] for x in PLANES[case]])
    if not complete: return numbers,None,thresholds
    e=read(out/'cn_number_ledger.csv'); t=read(out/'transport_number_ledger.csv')
    np.testing.assert_allclose(e['number_new'][::2],t['before'],atol=4e-13,rtol=0)
    np.testing.assert_allclose(e['number_old'][1::2],t['after_transverse2'],atol=4e-13,rtol=0)
    checkpoint=np.r_[e['number_old'][0],e['number_new'][1::2]]
    np.testing.assert_allclose(checkpoint[[round(x/.02) for x in PLANES[case]]],numbers,atol=4e-13,rtol=0)
    ops={k:e[k].reshape(-1,2).sum(axis=1) for k in ('inelastic','stopping','straggling_boundary')}
    ops.update(escape=t['before']-t['after_transverse1']+t['after_angle']-t['after_transverse2'],
               angle=t['after_transverse1']-t['after_angle'])
    np.testing.assert_allclose(sum(ops.values()),checkpoint[:-1]-checkpoint[1:],atol=4e-13,rtol=0)
    intervals=[]
    for a,b in zip((0.,*PLANES[case][:-1]), PLANES[case]):
        lo,hi=round(a/.02),round(b/.02)
        intervals.append(dict({k:float(v[lo:hi].sum()) for k,v in ops.items()},total=checkpoint[lo]-checkpoint[hi]))
    return numbers,intervals,thresholds


def save(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    rows=[]; budgets=[]; energy_cuts=[]
    fig,(ax,bx)=plt.subplots(2,1,figsize=(9,7.8),sharex=True,layout='constrained')
    for case,planes in PLANES.items():
        ng,gpu,gt=gpu_numbers(case)
        if ng is None: continue
        seeds, fluka,ft=reference(case); ref=seeds.mean(axis=0); delta=ng-ref
        n=(400000 if case=='water230' else 2*N)
        for j,x in enumerate(planes):
            rows.append(dict(case=case, depth_cm=x,depth_over_peak=x/planes[7],
                fluka=ref[j],gpu=ng[j],difference_pp=100*delta[j],relative_percent=100*delta[j]/ref[j],
                fluka_binomial_se_pp=100*np.sqrt(ref[j]*(1-ref[j])/n),FLUKA_seed1=seeds[0,j],FLUKA_seed2=seeds[1,j]))
            for k,g in enumerate(THRESHOLD_GROUPS):
                energy_cuts.append(dict(case=case,depth_cm=x,minimum_energy_MeV=1+g*.518,
                    FLUKA=ft[j,k],GPU=gt[j,k],difference_pp=100*(gt[j,k]-ft[j,k])))
            if gpu is not None:
                a=0 if j==0 else planes[j-1]
                values=dict(case=case,start_cm=a,end_cm=x)
                values.update({f'FLUKA_{k}_pp':100*v for k,v in fluka[j].items()})
                values.update({f'GPU_{k}_pp':100*v for k,v in gpu[j].items()})
                values['extra_crossing_gained_pp']=100*(fluka[j]['total']-gpu[j]['total'])
                budgets.append(values)
        u=np.array(planes)/planes[7]
        ax.plot(u,100*delta,'o-',label=case)
        bx.plot(u,100*delta/ref,'o-',label=case)
    for axx in (ax,bx):
        axx.axhline(0,color='0.6',lw=.8);axx.axvline(1,color='0.55',lw=.8,ls='--');axx.grid(alpha=.25);axx.legend()
    ax.set(ylabel='GPU − FLUKA (pp of incident primary)',title='Cuboid primary crossings · paper T · 11×11 · no jump')
    bx.set(xlabel='Depth / near-peak plane',ylabel='GPU − FLUKA (% of FLUKA)')
    save(WORK/'crossings.csv',rows);save(WORK/'interval_number_budget.csv',budgets)
    save(WORK/'crossings_by_energy_threshold.csv',energy_cuts)
    fig.savefig(WORK/'crossings.pdf');plt.close(fig)
    for r in rows:
        if PLANES[r['case']].index(r['depth_cm']) in (2,7): print(r)


if __name__=='__main__':main()
