#!/usr/bin/env python3
"""Project the verified FLUKA joint birth distribution onto the Water230 grid."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_water230_source_lineage import CENTERS, EMIN, H, NG, read
from run_water230_full_fine_t import digest, write

THETA = np.array([0, 4, 10, 16, 22, 30, 40, 50, 60, 70, 80, 90, 105, 125, 150, 180.])
NC = len(THETA)-1
EDGES = EMIN+np.arange(NG+1)*H
LABELS = ('all', 'cutoff', 'backward', 'outside_chart', 'transported')


def project(nc, nphi, n, chart_width=2.0, *, acceptance_half_width=None):
    """Rotate uniform-in-solid-angle annuli and push probability onto Q1 nodes."""
    if not np.isfinite(chart_width) or chart_width <= 0:
        raise ValueError('chart_width must be finite and positive')
    if acceptance_half_width is None:
        acceptance_half_width = chart_width
    if not np.isfinite(acceptance_half_width) or acceptance_half_width <= 0:
        raise ValueError('acceptance_half_width must be finite and positive')
    du = chart_width/(n+1)
    na = n*n
    nodes = du*(np.arange(n)-(n-1)/2)
    u,v = np.meshgrid(nodes,nodes)
    xyz = np.stack((u.ravel(),v.ravel(),np.ones(na)),axis=1)
    xyz /= np.linalg.norm(xyz,axis=1,keepdims=True)
    mu=xyz[:,2]
    e1=np.cross(np.tile([0.,1.,0.],(na,1)),xyz)
    e1/=np.linalg.norm(e1,axis=1,keepdims=True)
    e2=np.cross(xyz,e1)
    phi=2*np.pi*(np.arange(nphi)+.5)/nphi
    tangent = np.cos(phi)[None,:,None]*e1[:,None,:]+np.sin(phi)[None,:,None]*e2[:,None,:]
    d=np.cos(np.radians(THETA))
    prob=np.zeros((NC,na,na))
    fractions=np.zeros((NC,na,3))
    for b in range(NC):
        c=d[b+1]+(d[b]-d[b+1])*(np.arange(nc)+.5)/nc
        xyzout=xyz[:,None,None,:]*c[None,:,None,None]+tangent[:,None,:,:]*np.sqrt(1-c*c)[None,:,None,None]
        for i in range(na):
            x,y,z=xyzout[i].reshape(-1,3).T
            forward=z>0
            accept=forward & (np.abs(x)<=acceptance_half_width*z) & (np.abs(y)<=acceptance_half_width*z)
            uf=x[accept]/z[accept];vf=y[accept]/z[accept]
            outer=(np.abs(uf)>nodes[-1])|(np.abs(vf)>nodes[-1])
            fractions[b,i]=np.array([np.sum(forward),np.sum(accept),np.sum(outer)])/(nc*nphi)
            # The outer strip within the physical chart projects to the nearest
            # interior nodes. No probability from outside the chart is recycled.
            uind=np.clip((uf-nodes[0])/du,0,n-1)
            vind=np.clip((vf-nodes[0])/du,0,n-1)
            iu=np.clip(np.floor(uind).astype(int),0,n-2)
            iv=np.clip(np.floor(vind).astype(int),0,n-2)
            a=uind-iu
            b1=vind-iv
            for x0,y0,p in ((0,0,(1-a)*(1-b1)),(1,0,a*(1-b1)),(0,1,(1-a)*b1),(1,1,a*b1)):
                prob[b,i] += np.bincount((iv+y0)*n+iu+x0,weights=p,minlength=na)/(nc*nphi)
    np.testing.assert_allclose(prob.sum(axis=2),fractions[:,:,1],atol=2e-14,rtol=0)
    return prob,fractions,mu


def energy(samp,track):
    r=samp[(samp[:,2]==101)&(samp[:,7]==2)]
    assert len(r)>0 and np.all(r[:,3]>=EMIN)
    band=np.clip(np.searchsorted(THETA,np.degrees(np.arccos(np.clip(r[:,5],-1,1))),side='right')-1,0,NC-1)
    pin=np.floor((r[:,3]-EMIN)/H).astype(int)
    ratio=r[:,4]/r[:,3]
    k=np.zeros((NC,NG,NG)) # band, output energy, input energy
    cut=np.zeros((NC,NG,2))
    raw=np.zeros((NC,NG,2))
    center_emb=np.zeros((NG,2))
    for e,ein in enumerate(CENTERS):
        lo,hi=max(0,e-4),min(NG,e+5)
        path=track[lo:hi].sum()
        window=(pin>=lo)&(pin<hi)
        if path==0:
            assert not window.any()
            continue
        t=ratio[window]*ein; c=band[window]; w=r[window,6]
        assert np.all((t>=0)&(t<EDGES[-1]))
        retain=t>=EMIN
        # Pool event weights before dividing by path; summing many copies of
        # w/path separately can make independently binned totals drift apart.
        raw[:,e,0]=np.bincount(c,weights=w,minlength=NC)/path
        raw[:,e,1]=np.bincount(c,weights=t*w,minlength=NC)/path
        cut[:,e,0]=np.bincount(c[~retain],weights=w[~retain],minlength=NC)/path
        cut[:,e,1]=np.bincount(c[~retain],weights=t[~retain]*w[~retain],minlength=NC)/path
        targets=np.floor((t[retain]-EMIN)/H).astype(int)
        k[:,:,e]=np.bincount(c[retain]*NG+targets,weights=w[retain],minlength=NC*NG).reshape(NC,NG)/path
        center_emb[e]=(r[window,4].size,path)
    np.testing.assert_allclose(k.sum(1)+cut[:,:,0],raw[:,:,0],atol=3e-16,rtol=0)
    # The energy score uses the energy-group centre for transported births.
    grid_moment=np.einsum('boe,o->be',k,CENTERS)
    np.testing.assert_allclose(np.minimum(np.abs(grid_moment+cut[:,:,1]-raw[:,:,1]),H*.5*k.sum(1)),
                               np.abs(grid_moment+cut[:,:,1]-raw[:,:,1]),atol=3e-16,rtol=0)
    return k,cut,grid_moment,center_emb,r


def rates(k,cut,ek,fractions):
    na = fractions.shape[1]
    pair=np.stack((k.sum(1),ek),axis=-1)
    f,chart,_=fractions.transpose(2,0,1)
    geom=np.stack((1-f,f-chart,chart))
    excluded=np.einsum('kba,bec->eakc',geom,pair)
    low=np.broadcast_to(cut.sum(0)[:,None,:],(NG,na,2))
    result=np.concatenate(((excluded.sum(2)+low)[:,:,None,:],low[:,:,None,:],excluded),axis=2)
    np.testing.assert_allclose(result[:,:,0],result[:,:,1:].sum(2),atol=4e-15,rtol=0)
    assert result.min()>=-1e-15
    return np.maximum(result,0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('events',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--angle',type=int,choices=(11,21),default=11)
    a=p.parse_args();n=a.angle;a.out.mkdir(parents=True,exist_ok=True)
    inputs=[q for q in sorted(a.events.iterdir()) if (q/'manifest.json').exists()]
    assert len(inputs)==3
    rows=[read(q) for q in inputs]
    track=np.sum([d[3][:,1] for d in rows],axis=0)
    k,cut,ek,coverage,r=energy(np.concatenate([d[0] for d in rows]),track)
    prob,frac,mu=project(48,384,n)
    prob_check,frac_check,_=project(24,192,n)
    rate=rates(k,cut,ek,frac)
    check=rates(k,cut,ek,frac_check)
    max_chart_err=float(np.max(np.abs(rate[:,:,4,0]-check[:,:,4,0])))
    assert max_chart_err<1.2e-4,max_chart_err
    assert np.max(np.sum(np.abs(prob-prob_check),axis=2))<.025
    A=prob*mu[None,:,None]**2/mu[None,None,:]**3
    np.testing.assert_allclose(A @ (mu**3),frac[:,:,1]*mu[None,:]**2,atol=2e-14,rtol=0)
    bands_active=np.flatnonzero((prob>0).any(axis=(1,2)))
    energy_trans=np.ascontiguousarray(k[bands_active],dtype='<f4')
    angle_trans=np.ascontiguousarray(A[bands_active],dtype='<f4')
    file=a.out/'joint_source.bin'
    with file.open('wb') as f:
        np.array([812303,NG,n,n,len(bands_active),len(LABELS)],dtype='<i4').tofile(f)
        energy_trans.tofile(f)
        angle_trans.tofile(f)
        np.asarray(rate,dtype='<f8').tofile(f)
    axis=n*n//2
    keys=[f'{name}_{m}' for name in LABELS for m in ('rate_per_cm','birth_energy_MeV_per_cm')]
    np.savetxt(a.out/'per_parent_axial.csv',np.column_stack((np.arange(NG),CENTERS,coverage,rate[:,axis].reshape(NG,-1))),
               delimiter=',',comments='',fmt='%.15g',header=','.join(['group','energy_MeV','nearby_births','sample_path_cm',*keys]))
    j=442
    box=(r[:,3]>=225)&(r[:,3]<231)&(r[:,4]>=EMIN)
    rr=r[box]
    exp=(rr[:,11]>0)&(np.abs(rr[:,9])<=rr[:,11])&(np.abs(rr[:,10])<=rr[:,11])
    write(a.out/'joint_source_manifest.json',dict(mode='Primary Code 101; both birth marginals and their dependence from the same FLUKA events',
        angular_grid=[n,n], file_sha256=digest(file),builder_sha256=digest(__file__), seeds=[d[1] for d in rows],input_manifests={str(q):digest(q/'manifest.json') for q in inputs},
        parent_window='Nine fine groups (0.518 MeV wide), clipped to available range, rate from weighted track in those same groups',
        output_energy='Mapped by measured child/parent ratio to parent cell centre, then placed in target group; below 1 MeV counted but not transported',
        angle_edges_deg=THETA.tolist(),active_angular_intervals=bands_active.tolist(),angular_quadratures=[[48,384],[24,192]],
        max_angular_row_L1_quad_difference=float(np.max(np.sum(np.abs(prob-prob_check),axis=2))),
        max_transported_rate_quad_difference_cm_inv=max_chart_err,
        projected_weights='mu_in^2 / mu_out^3 times the annular probability pushed to Q1 angle nodes',
        built_axis_birth_fractions_group442=dict(zip(LABELS,(rate[j,axis,:,0]/rate[j,axis,0,0]).tolist())),
        rate_per_cm_group442=dict(zip(LABELS,rate[j,axis,:,0].tolist())),
        birth_energy_MeV_per_cm_group442=dict(zip(LABELS,rate[j,axis,:,1].tolist())),
        lab_direct_chart_fraction_above_1MeV_parent225to231=float(np.average(exp,weights=rr[:,6])),
        projected_chart_fraction_above_1MeV_parent_group442=float(rate[j,axis,4,0]/(rate[j,axis,0,0]-rate[j,axis,1,0])),
        modeled_cutoff_and_out_of_chart_births_are_not_deposition=True))
    print(f'{file}: {len(bands_active)} angular intervals reach the chart, from {len(r)} labeled protons',flush=True)


if __name__=='__main__':
    main()
