"""Diagnose Water230 crossing excess using archived balances and matched phase snapshots."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from audit_cuboid_primary_crossings import ARCHIVE, PLANES as ALL_PLANES, N as OLD_N, SEEDS as OLD_SEEDS, WORK as PARENT, read
from report_cuboid_primary_crossings import raw,save
from run_cuboid_primary_phase_audit import WORK, PLANES, SEEDS, N


def archived(case):
    seeds,n=((1231307,2231307),200000) if case=='water230' else (OLD_SEEDS,OLD_N)
    with ThreadPoolExecutor(2) as pool:
        loaded=list(pool.map(lambda s:raw(case,s,n),seeds))
    c,h=list(zip(*loaded));h=np.concatenate(h)
    c1,c2=c;c2[:,0]+=n
    return np.concatenate((c1,c2)),h,2*n


def cohort(c,x):
    return c[np.isclose(c[:,2],x,atol=1e-10,rtol=0)&(c[:,3]>=1)]


def bin_rates(groups, entry_e, kept, project):
    # Coarsen exact GPU bin boundaries; enough reference counts to estimate each rate.
    edges=np.r_[np.arange(0,500,groups),500];en=1+.518*edges
    den=np.histogram(entry_e,bins=en)[0]; num=np.histogram(entry_e[kept],bins=en)[0]
    gpu=np.add.reduceat(project,edges[:-1]); p=kept.mean()
    rate=np.divide(num,den,out=np.full(len(den),p),where=den>=25)
    return np.dot(gpu/gpu.sum(),rate),np.abs(gpu[den<25]).sum(),np.sum(gpu[gpu<0])


def balance():
    crosses=read_cases();rows=[];escape_rows=[]
    for case,(c,h,n) in crosses.items():
        planes=ALL_PLANES[case];a,b=planes[2],planes[7]
        ga=read(PARENT/case/'gpu'/'primary_crossing_spectrum.csv')
        def spectrum(x):
            s=ga[np.isclose(ga['depth_cm'],x,atol=1e-10,rtol=0)]
            np.testing.assert_array_equal(s['group'],np.arange(500));return s['number_current']
        ea,eb=cohort(c,a),cohort(c,b)
        ids=ea[:,0].astype(int); got=np.isin(ids,eb[:,0].astype(int))
        joined_late=len(eb)-got.sum(); assert joined_late/n < 1e-4
        f0,f1=len(ea)/n,len(eb)/n;g0,g1=spectrum(a).sum(),spectrum(b).sum()
        pb,pg=f1/f0,g1/g0
        for groups in (4,8,12):
            pe,uncovered,negative=bin_rates(groups,ea[:,3],got,spectrum(a))
            row=dict(case=case,start_cm=a,end_cm=b,FLUKA_start=f0,GPU_start=g0,FLUKA_end=f1,GPU_end=g1,
                FLUKA_retention=pb,GPU_retention=pg,FLUKA_retention_at_GPU_energy_mix=pe,
                entry_number_contribution_pp=100*(g0-f0)*pb,
                entry_energy_mix_contribution_pp=100*g0*(pe-pb),
                residual_after_matching_entry_count_energy_pp=100*g0*(pg-pe),
                unchecked_sparse_GPU_mass_pp=100*uncovered,negative_GPU_group_mass=negative,
                bin_width_MeV=groups*.518,new_FLUKA_at_end_pp=100*joined_late/n)
            np.testing.assert_allclose(sum(row[k] for k in ('entry_number_contribution_pp','entry_energy_mix_contribution_pp','residual_after_matching_entry_count_energy_pp')),100*(g1-f1),atol=1e-12)
            rows.append(row)
        for a,b in ((planes[0],planes[1]),(planes[1],planes[2])):
            in_ids=cohort(c,a)[:,0].astype(int)-1
            el=h['fate_elastic100'][in_ids]>0
            lost=np.isin(h['fate'][in_ids],[14,900])&(h['max_z_cm'][in_ids]<b)
            esc=lost.sum(); escaped_after_elastic=(lost&el).sum()
            first=h['first_elastic_z_cm'][in_ids]
            r=dict(case=case,start_cm=a,end_cm=b,entered=len(in_ids),escaped=esc,
                   escaped_with_first_elastic_in_interval=(lost&el&(first>=a)&(first<b)).sum(),
                   escaped_after_elastic=escaped_after_elastic,FLUKA_escape_pp=100*esc/n)
            escape_rows.append(r)
    save(WORK/'near_peak_entry_matching.csv',rows);save(WORK/'fluka_escaped_history.csv',escape_rows)
    for row in [*rows,*escape_rows]: print(row)


def read_cases():
    return {case:archived(case) for case in PLANES}


def phase(cases):
    rows=[];curves={}
    yz=np.linspace(-4,4,15); slopes=-1+np.arange(1,12)*2/12
    z,y,v,u=np.meshgrid(yz,yz,slopes,slopes,indexing='ij',sparse=True)
    r2=y*y+z*z; p2=u*u+v*v; j=(1+p2)**-1.5
    space=np.ones(15);space[[0,-1]]=.5
    wyz=space[:,None,None,None]*space[None,:,None,None]
    wgpu=wyz*j*(8/14)**2*(2/12)**2*.518
    for c in cases:
        planes=PLANES[c]
        folder=WORK/c/'gpu';assert (folder/'complete').exists()
        orig=read(PARENT/c/'gpu/primary_crossing_spectrum.csv')
        raw_parts=[]
        for seed in SEEDS:
            path=WORK/c/f'fluka-{seed}'
            assert (path/'complete').exists()
            src=np.loadtxt(path/'audit001_PRIMARY_CROSSINGS.csv',delimiter=',',skiprows=1,usecols=(0,1,2,3,4,5,10,13,14,15,16))
            assert np.all(src[:,4]==1) and np.all(src[:,5]>0)
            np.testing.assert_allclose(np.sum(src[:,[5,9,10]]**2,axis=1),1,atol=1e-9,rtol=0)
            keys=(src[:,0].astype(int)-1)*12+src[:,1].astype(int)-1
            raw_parts.append(src[np.unique(keys,return_index=True)[1]])
        data=np.concatenate(raw_parts)
        for x in planes:
            fl=data[np.isclose(data[:,2],x,atol=1e-10,rtol=0)&(data[:,3]>=1)]
            e=fl[:,3];rf2=fl[:,7]**2+fl[:,8]**2; f1,f2=fl[:,9]/fl[:,5],fl[:,10]/fl[:,5]; pf2=f1*f1+f2*f2
            g=np.memmap(folder/f'primary_phase_step{round(x/.02)}.bin',mode='r',dtype=np.float64,shape=(500,15,15,11,11))
            phase=np.einsum('eijkm,ijkm->ijkm',g,wgpu,optimize=True)
            energy=np.einsum('eijkm,ijkm->e',g,wgpu,optimize=True)
            base=orig[np.isclose(orig['depth_cm'],x,atol=1e-10,rtol=0)]['number_current']
            np.testing.assert_allclose(energy,base,atol=1e-13,rtol=2e-11)
            en=1+.518*(np.arange(500)+.5)
            gp=phase.sum();fp=len(fl)/(2*N)
            for typ,count,re,sc in [('FLUKA',fp,rf2,pf2),('GPU',gp,r2,p2)]:
                if typ=='GPU':
                    avg=lambda q: (q*phase).sum()/gp
                    emag=np.dot(en,energy)/gp; estd=np.sqrt(np.dot((en-emag)**2,energy)/gp)
                    tail=avg((p2>.25**2)&(r2>2.5**2)); elastic=np.nan
                else:
                    avg=lambda q:np.mean(q)
                    emag=e.mean();estd=e.std();tail=avg((pf2>.25**2)&(rf2>2.5**2));elastic=np.mean(fl[:,6]>0)
                rows.append(dict(case=c,depth_cm=x,code=typ,count=count,mean_energy_MeV=emag,energy_sd_MeV=estd,
                    r_rms_cm=np.sqrt(avg(re)),r_gt_2p5=avg(re>2.5**2),slope_rms=np.sqrt(avg(sc)),
                    slope_gt_0p20=avg(sc>.20**2),slope_gt_0p25=avg(sc>.25**2),
                    slope_gt_0p35=avg(sc>.35**2),slope_gt_0p50=avg(sc>.50**2),
                    r_gt_2p5_and_slope_gt_0p25=tail,prior_elastic_fraction=elastic))
            curves[c,x]=(np.rad2deg(np.arctan(np.sqrt(pf2))), np.rad2deg(np.arctan(np.sqrt(p2))), phase)
    save(WORK/'phase_moments.csv',rows)
    fig,axs=plt.subplots(len(cases),3,figsize=(11,3*len(cases)),layout='constrained',sharex=True,sharey=True,squeeze=False)
    a=np.arange(0.,36.,.5)
    for i,c in enumerate(cases):
        planes=PLANES[c]
        for ax,x in zip(axs[i],planes):
            f,p,g=curves[c,x];ax.plot(a,[np.mean(f>v) for v in a],label='FLUKA');ax.step(a,[(g*(p>v)).sum()/g.sum() for v in a],where='post',label='GPU');ax.set_title(f'{c} · {x:g} cm');ax.set_yscale('log');ax.set_ylim(1e-5,1.05);ax.grid(alpha=.2)
    for ax in axs[-1]:ax.set_xlabel('Angle threshold (degrees)')
    for ax in axs[:,0]:ax.set_ylabel('Fraction above angle')
    axs[0,0].legend();fig.savefig(WORK/'phase_angle_tails.pdf');plt.close(fig)
    for r in rows: print(r)


def main():
    a=argparse.ArgumentParser();a.add_argument('task',choices=('balance','phase'));a.add_argument('--case',choices=PLANES);args=a.parse_args()
    if args.task=='balance':balance()
    else:phase([args.case] if args.case else list(PLANES))


if __name__=='__main__':main()
