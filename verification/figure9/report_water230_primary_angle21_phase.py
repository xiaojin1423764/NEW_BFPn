"""Compare the same paper-T Water230 primary phase and loss budget at 11 and 21 angles."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from audit_cuboid_primary_crossings import read
from report_cuboid_primary_crossings import save
from run_cuboid_primary_phase_audit import WORK, SEEDS, N

BASE=WORK/'water230'
DEPTHS=(6.,20.)


def fluka():
    result={d:[] for d in DEPTHS};escapes=[]
    for s in SEEDS:
        folder=BASE/f'fluka-{s}';assert (folder/'complete').exists()
        a=np.loadtxt(folder/'audit001_PRIMARY_CROSSINGS.csv',delimiter=',',skiprows=1,usecols=(0,1,2,3,4,5,13,14,15,16))
        assert np.all(a[:,4]==1) and np.all(a[:,5]>0)
        h=read(folder/'audit001_HISTORY.csv');np.testing.assert_array_equal(h['history'],np.arange(1,N+1))
        index=(a[:,0].astype(int)-1)*12+a[:,1].astype(int)-1
        a=a[np.unique(index,return_index=True)[1]]
        for d in DEPTHS:
            v=a[np.isclose(a[:,2],d,atol=1e-10,rtol=0)&(a[:,3]>=1)]
            result[d].append(v)
            if d==6:
                ix=v[:,0].astype(int)-1
                escapes.append(np.count_nonzero(np.isin(h['fate'][ix],[14,900])&(h['max_z_cm'][ix]<20))/N)
    return {d:np.concatenate(v) for d,v in result.items()},float(np.mean(escapes))


def gpu(out,n):
    assert (out/'complete').exists()
    energy=read(out/'cn_number_ledger.csv');transport=read(out/'transport_number_ledger.csv')
    cn={k:energy[k].reshape(-1,2).sum(axis=1) for k in ('inelastic','stopping','straggling_boundary')}
    cn['lateral']=transport['before']-transport['after_transverse1']+transport['after_angle']-transport['after_transverse2']
    cn['angle_boundary']=transport['after_transverse1']-transport['after_angle']
    mass=np.r_[energy['number_old'][0],energy['number_new'][1::2]]
    np.testing.assert_allclose(mass[:-1]-mass[1:],sum(cn.values()),rtol=0,atol=4e-13)
    budget={k:float(v[300:1000].sum()) for k,v in cn.items()}
    yz=np.linspace(-4,4,15);uv=-1+np.arange(1,n+1)*2/(n+1)
    z,y,v,u=np.meshgrid(yz,yz,uv,uv,indexing='ij',sparse=True)
    r2=y*y+z*z; slope2=u*u+v*v; w=(1+slope2)**-1.5*(8/14)**2*(2/(n+1))**2*.518
    yz_w=np.ones(15);yz_w[[0,-1]]=.5
    w=w*yz_w[:,None,None,None]*yz_w[None,:,None,None]
    check=read(out/'primary_crossing_spectrum.csv')
    phases={}
    for d in DEPTHS:
        k=round(d/.02)
        g=np.memmap(out/f'primary_phase_step{k}.bin',mode='r',dtype=np.float64,shape=(500,15,15,n,n))
        # Sum energy first to produce a small transverse/angular distribution.
        phase=g.sum(axis=0)*w
        group=np.einsum('eijkm,ijkm->e',g,w,optimize=True)
        selected=check[np.isclose(check['depth_cm'],d,rtol=0,atol=1e-10)]['number_current']
        np.testing.assert_allclose(group,selected,rtol=2e-11,atol=1e-13)
        np.testing.assert_allclose(phase.sum(),mass[k],rtol=0,atol=3e-13)
        phases[d]=(r2,slope2,phase,mass[k])
    return phases,budget,cn['lateral'][:1000],mass[:1001]


def main():
    data,escape=fluka()
    models={n:gpu(BASE/('gpu' if n==11 else 'gpu-angle21'),n) for n in (11,21)}
    rows=[];fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    theta=np.arange(0,36.01,.25)
    for d,ax in zip(DEPTHS,axs[0]):
        a=data[d];r2=a[:,6]**2+a[:,7]**2;slope2=(a[:,8]/a[:,5])**2+(a[:,9]/a[:,5])**2
        combine=[('FLUKA',r2,slope2,np.ones(len(a))/len(a),len(a)/(2*N))]
        for n,(phases,*_) in models.items():
            r2,slope2,j,jtot=phases[d];combine.append((f'{n}x{n}',r2,slope2,j/jtot,jtot))
        for label,r2,slope2,w,jtot in combine:
            def avg(q): return float((w*q).sum())
            ang=np.degrees(np.arctan(np.sqrt(slope2)))
            values=[avg(ang>x) for x in theta]
            ax.plot(theta,values,label=label)
            row=dict(depth_cm=d,case=label,number_current=jtot,r_rms_cm=np.sqrt(avg(r2)),angle_rms_deg=np.sqrt(avg(ang**2)))
            row.update({f'fraction_angle_gt_{cut}deg':avg(ang>cut) for cut in (10,14,16,20,25,30)})
            rows.append(row)
        ax.set(xlabel='Angle threshold (degrees)',ylabel='Fraction above threshold',yscale='log',title=f'Forward primary tail at {d:g} cm',ylim=(1e-6,1.2));ax.grid(alpha=.25);ax.legend()
    lateral,mass=axs[1];x=.02*np.arange(1001)
    for n,(_,_,l,j) in models.items():
        lateral.plot(x[300:],100*np.r_[0,np.cumsum(l[300:])],label=f'{n}x{n}');mass.plot(x,j,label=f'{n}x{n}')
    lateral.scatter([20],[100*escape],label='FLUKA',marker='x',color='k')
    mass.scatter(DEPTHS,[len(data[d])/(2*N) for d in DEPTHS],label='FLUKA',marker='x',color='k')
    lateral.set(xlabel='Depth (cm)',ylabel='Loss (% of incident primaries)',title='Transverse loss after 6 cm')
    mass.set(xlabel='Depth (cm)',ylabel='Forward current per incident',title='Primary crossings')
    for ax in axs[1]:ax.grid(alpha=.25);ax.legend()
    save(BASE/'angle_grid_11_21_phase_metrics.csv',rows)
    budget={f'{n}x{n}':v[1] for n,v in models.items()}
    budget['FLUKA']={'lateral':escape,'histories':2*N}
    (BASE/'angle_grid_11_21_budget.json').write_text(json.dumps(budget,indent=2)+'\n')
    fig.savefig(BASE/'angle_grid_11_21_phase.pdf');plt.close(fig)
    for r in rows:print(r)
    print(budget)


if __name__=='__main__':main()
