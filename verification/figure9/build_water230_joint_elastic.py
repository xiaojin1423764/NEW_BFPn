#!/usr/bin/env python3
"""Build a factorized elastic transport kernel from measured event pairs.

Fit no IDD. In each 10.36 MeV interval sort matched events into equal-count
polar-angle strata. Keep the exact empirical energy-ratio marginal in each
stratum and integrate its polar marginal by quantiles and uniform azimuth.
The conditional product is a discretization of the joint law: the number of
strata and angular quadrature are explicit controls. Never renormalize outflow.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from audit_water230_joint_elastic_baseline import RAW, ROOT, sha

NG, H, EMIN, GROUP = 500, .518, 1., 20
COARSE = NG//GROUP
EDGES = EMIN+np.arange(NG+1)*H
CENTERS = (EDGES[1:]+EDGES[:-1])/2
TALLY = ('below_cut_number','backward_number','angular_boundary_number',
         'recoil_kinetic_energy','below_cut_energy','backward_energy','angular_boundary_energy')


def gather(a):
    a=a.tocsr()
    a.sum_duplicates(); a.eliminate_zeros(); a.sort_indices()
    return (np.asarray(a.indptr,dtype='<i4'),np.asarray(a.indices,dtype='<i4'),a.data)


def paired_samples():
    folder=ROOT/'primary_joint_history'
    events=[]; hashes={}
    for seed in (1231407,2231407):
        src=folder/f'n200000_s{seed}'
        manifest=json.loads((src/'status.json').read_text())
        assert manifest['complete'], src
        p=src/'joint001_JOINT_EVENTS.csv'
        a=np.genfromtxt(p,delimiter=',',names=True)
        assert np.all(a['match_residual']<1e-6) and np.all(a['second_residual']-a['match_residual']>1e-5)
        assert np.all(a['energy_in']>0) and np.max(a['energy_out']-a['energy_in'])<1e-8
        assert np.min(a['energy_out'])>=0
        assert np.max(abs(a['cos_scatter']))<=1+1e-12
        events.append(np.c_[a['energy_in'],np.clip(a['energy_out']/a['energy_in'],0,1),np.clip(a['cos_scatter'],-1,1)])
        hashes[str(p)]=sha(p)
    exposure=[np.genfromtxt(p,delimiter=',',names=True) for p in RAW]
    count=sum(v['elastic_100_count'] for v in exposure).reshape(COARSE,GROUP).sum(1)
    length=sum(v['track_length_cm'] for v in exposure).reshape(COARSE,GROUP).sum(1)
    assert min(length)>=0 and (count[length==0]==0).all()
    rate=np.divide(count,length,out=np.zeros_like(length),where=length>0)
    return np.concatenate(events),rate,count,length,{**hashes,**{str(p):sha(p) for p in RAW}}


def modal_blocks(g, ratios):
    """Average exact P1 destination coefficients over sampled ratios."""
    if not len(ratios):
        return np.zeros((NG,4))
    a=np.zeros((NG,4)); lo,hi=EDGES[g:g+2]; mid=CENTERS[g]
    # Since ratio≤1, scaled source interval intersects at most two groups.
    first=np.floor((ratios*lo-EMIN)/H).astype(int)
    for d in (first,first+1):
        good=(d>=0)&(d<NG)&(ratios>0)
        r,j=ratios[good],d[good]
        left=np.maximum(lo,EDGES[j]/r); right=np.minimum(hi,EDGES[j+1]/r)
        keep=right>left
        j,r,left,right=j[keep],r[keep],left[keep],right[keep]
        aa,bb=2*(left-mid)/H,2*(right-mid)/H
        m0,m1,m2=bb-aa,(bb**2-aa**2)/2,(bb**3-aa**3)/3
        c=2*(r*mid-CENTERS[j])/H
        for jcol, val in enumerate((.5*m0,.5*m1,1.5*(r*m1+c*m0),1.5*(r*m2+c*m1))):
            a[:,jcol]+=np.bincount(j,weights=val,minlength=NG)/len(ratios)
    return a


def project(n, cosines, weights, nphi):
    """Forward Q1 probability map, columns = incident directions."""
    h=2/(n+1); z=np.linspace(-1,1,n+2)[1:-1]; u,v=np.meshgrid(z,z)
    xyz=np.stack([np.ones(n*n),u.ravel(),v.ravel()],axis=1)
    q=(xyz**2).sum(1)
    xyz/=np.sqrt(q)[:,None]
    tangent=np.stack([-xyz[:,1],xyz[:,0],np.zeros(n*n)],axis=1)
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    phi=2*np.pi*(np.arange(nphi)+.5)/nphi
    ring=np.cos(phi)[None,:,None]*tangent[:,None,:]+np.sin(phi)[None,:,None]*np.cross(xyz,tangent)[:,None,:]
    all_in=np.broadcast_to(np.arange(n*n)[:,None],(n*n,nphi))
    pieces=[];back=np.zeros(n*n);outside=np.zeros(n*n)
    for mu,wp in zip(cosines,weights):
        p=wp/nphi
        out=mu*xyz[:,None,:]+np.sqrt(max(0,1-mu*mu))*ring
        forward=out[:,:,0]>0
        back+=p*(~forward).sum(axis=1)
        source=all_in[forward]; direction=out[forward]; uv=direction[:,1:]/direction[:,:1]
        inside=np.all(abs(uv)<1,axis=1)
        outside+=p*np.bincount(source[~inside],minlength=n*n)
        source=source[inside]; dist=(uv[inside]+1)/h
        cell=np.floor(dist).astype(int); frac=dist-cell
        for dy in (0,1):
            for dx in (0,1):
                a=cell[:,0]+dx; b=cell[:,1]+dy
                w=p*(frac[:,0] if dx else 1-frac[:,0])*(frac[:,1] if dy else 1-frac[:,1])
                use=(a>=1)&(a<=n)&(b>=1)&(b<=n)
                outside+=np.bincount(source[~use],weights=w[~use],minlength=n*n)
                pieces.append((b[use]*n+a[use]-n-1,source[use],w[use]))
    r,c,w=(np.concatenate([p[k] for p in pieces]) for k in (0,1,2))
    P=sparse.coo_matrix((w,(r,c)),shape=(n*n,n*n)).tocsr()
    P.eliminate_zeros()
    inside=np.asarray(P.sum(axis=0)).ravel()
    np.testing.assert_allclose(inside+back+outside,1,atol=2e-13,rtol=0)
    # Current conservation: loss uses sqrt(q_in); convert gain back to psi.
    J=q**-1.5
    transfer=P.multiply((np.sqrt(q)*J)[None,:]).multiply(1/J[:,None]).tocsr()
    return transfer,inside,back,outside


def angular_identity(n):
    return project(n,[1.],[1.],4)


def build(output,n,strata,polar,nphi,mode):
    output.mkdir(parents=True,exist_ok=True)
    events,rates,counts,paths,hashes=paired_samples()
    ia, av, ir, ev, elf = [],[],[],[],[]
    dense_loss=np.zeros((NG,n*n,len(TALLY),2))
    mass=np.array([H,0]); energy=np.c_[CENTERS*H,np.full(NG,H**2/6)]
    h=2/(n+1);z=np.linspace(-1,1,n+2)[1:-1];u,v=np.meshgrid(z,z);q=(1+u*u+v*v).ravel()
    audit=[]
    ebins=np.digitize(events[:,0],EDGES[::GROUP])-1
    for b in range(COARSE):
        items=events[ebins==b,1:]
        groups=range(b*GROUP,(b+1)*GROUP)
        if rates[b]>0 and len(items)<50:
            raise ValueError(f'Positive rate without sufficient paired sample in interval {b}: {len(items)}')
        if not len(items):
            items=np.array([[1.,1.]]) # inert zero-rate interval
        sets=np.array_split(items[np.argsort(items[:,1],kind='stable')],strata if rates[b]>0 else 1)
        joint_mom=items[:,0]*(1-items[:,1]); represented=0.
        stats=dict(Elo=EDGES[b*GROUP],Ehi=EDGES[(b+1)*GROUP],events=int(np.sum(ebins==b)),
                   rate_cm_inv=rates[b],rate_events=int(counts[b]),path_cm=float(paths[b]),
                   mean_ratio=float(items[:,0].mean()),mean_one_minus_cos=float(np.mean(1-items[:,1])),
                   observed_mixed=float(joint_mom.mean()),axis_backwards=0.,axis_angular_loss=0.)
        # Serialize angle rows per band, then bin. Energy rows are per band then output group.
        for s in range(strata):
            if s>=len(sets):
                ia.append((s,b,sparse.csr_matrix((n*n,n*n))));continue
            a=sets[s]; prob=len(a)/len(items)
            r,cos=a.T; cg=[x.mean() for x in np.array_split(cos,min(polar,len(cos)))]; cw=[len(x)/len(cos) for x in np.array_split(cos,min(polar,len(cos)))]
            represented+=prob*r.mean()*np.dot(1-np.asarray(cg),cw)
            if mode=='energy':
                A,inside,back,angular=angular_identity(n)
            else:
                A,inside,back,angular=project(n,cg,cw,nphi)
            ia.append((s,b,A))
            stats['axis_backwards']+=prob*back[n*n//2]; stats['axis_angular_loss']+=prob*angular[n*n//2]
            for g in groups:
                if not rates[b]:
                    continue
                m=modal_blocks(g,r).reshape(NG,2,2)
                # Separate exact lower-energy outflow from kinetic-energy transfer.
                num=np.einsum('p,gpi->i',mass,m)
                kin=np.einsum('gp,gpi->i',energy,m)
                retained_including_angles=kin
                allout=r.mean()*energy[g]
                tr=rates[b]*prob
                if num[0]>H+1e-12 or kin[0]>allout[0]+1e-11:
                    raise ValueError('Energy remap creates particles or kinetic energy')
                d=dense_loss[g]
                d[:,0]+=tr*(mass-num)
                d[:,1]+=tr*back[:,None]*num
                d[:,2]+=tr*angular[:,None]*num
                d[:,3]+=tr*(energy[g]-allout)
                d[:,4]+=tr*(allout-retained_including_angles)
                d[:,5]+=tr*back[:,None]*kin
                d[:,6]+=tr*angular[:,None]*kin
                for j in np.flatnonzero(np.any(m!=0,axis=(1,2))):
                    ev.append((s,j,g,*(tr*m[j].ravel())))
        audit.append(dict(stats,represented_mixed=represented))
    # Verify the written operator's weighted adjoint against the *separately*
    # calculated loss account for every single energy/angle and both DG modes.
    A={(s,b):a for s,b,a in ia}
    NN=np.repeat(np.c_[np.full(NG,H),np.zeros(NG)][:,None,:],n*n,axis=1)*rates[np.arange(NG)//GROUP,None,None]*np.sqrt(q)[None,:,None]
    EE=np.repeat(energy[:,None,:],n*n,axis=1)*rates[np.arange(NG)//GROUP,None,None]*np.sqrt(q)[None,:,None]
    retained={(s,b):np.asarray((q**-1.5)@a).ravel()/(q**-1.5) for (s,b),a in A.items()}
    for s,j,g,c0,c1,c2,c3 in ev:
        c=np.array([[c0,c1],[c2,c3]])
        v=retained[s,g//GROUP][:,None]
        NN[g]-=v*(mass@c); EE[g]-=v*(energy[j]@c)
    ns=np.max(abs(NN-dense_loss[:,:,:3,:].sum(axis=2)*np.sqrt(q)[None,:,None]))
    es=np.max(abs(EE-dense_loss[:,:,3:,:].sum(axis=2)*np.sqrt(q)[None,:,None]))
    assert ns<1e-12 and es<1e-10, (ns,es)
    # CSR rows without per-row padding; columns are incoming angle or energy.
    ao=[0]; ac=[]; ax=[]
    for s in range(strata):
        for b in range(COARSE):
            ptr,ix,w=gather(A[s,b]);ao.extend(ao[-1]+ptr[1:]);ac.extend(ix);ax.extend(w)
    eo=[0]; ec=[]; ex=[]
    key={}
    for s,j,g,*c in ev:
        key.setdefault((s,j),[]).append((g,c))
    for s in range(strata):
        for j in range(NG):
            for g,c in sorted(key.get((s,j),[])):
                ec.append(g);ex.extend(c)
            eo.append(len(ec))
    name=output/'kernel.bin'
    with name.open('wb') as f:
        for a in (np.asarray([713302,NG,n,strata,COARSE,len(ac),len(ec)],dtype='<i4'),
                  rates[np.arange(NG)//GROUP].astype('<f8'),np.asarray(ao,dtype='<i4'),np.asarray(ac,dtype='<i4'),np.asarray(ax,dtype='<f8'),
                  np.asarray(eo,dtype='<i4'),np.asarray(ec,dtype='<i4'),np.asarray(ex,dtype='<f8'),dense_loss.astype('<f8')):
            a.tofile(f)
    (output/'kernel_manifest.json').write_text(json.dumps(dict(mode=mode,n=n,strata=strata,polar=polar,azimuth=nphi,
        angular_nnz=len(ac),energy_nnz=len(ec),input_sha256=hashes,kernel_sha256=sha(name),
        max_number_adjoint_residual=float(ns),max_energy_adjoint_residual=float(es),
        tally_names=TALLY,measurement_bins=audit),indent=2)+'\n')
    return name


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--angle',type=int,required=True)
    p.add_argument('--strata',type=int,default=8)
    p.add_argument('--polar',type=int,default=4)
    p.add_argument('--azimuth',type=int,default=32)
    p.add_argument('--mode',choices=('energy','joint'),default='joint')
    a=p.parse_args()
    if a.angle<3 or a.angle%2!=1 or min(a.strata,a.polar)<1 or a.azimuth<4 or a.azimuth%4:
        p.error('odd angle count, positive strata/polar count, and multiple-of-four azimuth required')
    print(build(a.output,a.angle,a.strata,a.polar,a.azimuth,a.mode))
