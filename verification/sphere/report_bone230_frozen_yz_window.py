#!/usr/bin/env python3
"""Score the frozen-primary Bone230 transverse enlargement on the original AB bins."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

from audit_bone230_core_implementation import DENSITY, DG, DX, E, RUN, csv, digest
from analyze_bone230_residual_budget import LATEST, SPLIT, stats
from fluka_reference import write
from run_sphere import SphereGeometry

GEOMETRY = SphereGeometry(20.,10.,0.)
DY = 8/15
X = (np.arange(2000)+.5)*DX
BASE_COEF = LATEST.parent/'secondary_reaction_coefficients.csv'
PLANES = 'sphere_dose_primary_loss_once_planes.csv'


def score_planes(folder, ny, n):
    a = csv(folder/PLANES)
    s, y, z = (a[k] for k in ('s_cm','y_cm','z_cm'))
    slab = np.rint(s/DX).astype(int)-1
    yi = np.rint(y/DY+ny/2).astype(int)
    zi = np.rint(z/DY+ny/2).astype(int)
    assert np.all((slab>=0)&(slab<n)) and np.all((yi>=0)&(yi<=ny)&(zi>=0)&(zi<=ny))
    np.testing.assert_allclose(s,DX*(slab+1),rtol=3e-12,atol=5e-14)
    np.testing.assert_allclose(y,(yi-ny/2)*DY,atol=1e-13,rtol=0)
    np.testing.assert_allclose(z,(zi-ny/2)*DY,atol=1e-13,rtol=0)
    flat = slab*(ny+1)+yi
    material = csv(folder/'sphere_dose_planes.csv')
    for coord in ('s_cm','y_cm','z_cm'):
        np.testing.assert_array_equal(a[coord],material[coord])
    v = a['total_area_dose']-material['primary_area_dose']
    return np.bincount(flat,weights=v,minlength=n*(ny+1)).reshape(n,ny+1)


def remap(rows, ny):
    # Same projected rectangle CDF as ab_bin_fractions, stored only on the
    # overlapping AB bins to avoid a mostly zero dense slab-by-y matrix.
    n,ny1=rows.shape[:2]
    assert ny1==ny+1
    y=(np.arange(ny+1)-ny/2)*DY
    s=(np.arange(n)+.5)*DX
    k,h=GEOMETRY.rotation[0,:2]
    a,b=sorted((abs(k)*DX,abs(h)*DY))
    start=(GEOMETRY.source[0]+GEOMETRY.radius+k*s[:,None]+h*y[None,:]-(a+b)/2).ravel()
    ix=np.floor(start/DX).astype(int)
    vertices=ix[:,None]+np.arange(int(np.ceil((a+b)/DX))+2)
    z=np.clip(vertices,0,len(X))*DX-start[:,None]
    cdf=np.where(z<a,np.maximum(z,0)**2/(2*a*b),
                 np.where(z>b,1-np.maximum(a+b-z,0)**2/(2*a*b),(z-a/2)/b))
    w=np.maximum(np.diff(cdf,axis=1),0)
    mass=w.sum(axis=1)
    bins=np.clip(vertices[:,:-1],0,len(X)-1)
    flat=rows.reshape(n*ny1,-1)
    assert np.all((mass>1e-13)|(np.max(abs(flat),axis=1)<1e-12))
    weights=np.divide(w,mass[:,None],where=mass[:,None]>0,out=np.zeros_like(w))
    idd=np.stack([np.bincount(bins.ravel(),(weights*f[:,None]).ravel(),minlength=len(X)) for f in flat.T],axis=1)
    np.testing.assert_allclose(idd.sum(axis=0),flat.sum(axis=0),atol=1e-10,rtol=1e-11)
    return idd


def report(out):
    latest, old = csv(LATEST), csv(SPLIT)
    for t in (latest,old):
        np.testing.assert_allclose(t['AB_depth_cm'],X,atol=1e-13,rtol=0)
    n,ny=2000,31
    folder=out/'run'/'secondary'
    check_old=remap(score_planes(RUN,15,n),15)[:,0]
    remap_error=float(np.max(abs(check_old-old['GPU_accepted_S0'])))
    np.testing.assert_allclose(check_old,old['GPU_accepted_S0'],atol=1e-7,rtol=0)
    data=csv(BASE_COEF)
    np.testing.assert_allclose(data['energy_MeV'],E,atol=1e-12,rtol=0)
    mpath=folder/'secondary_reaction_moments.bin'
    typ=np.dtype([('depth','<f8'),('mom','<f8',(len(E),ny+1,2))])
    assert mpath.stat().st_size==16+n*typ.itemsize
    with mpath.open('rb') as f:
        np.testing.assert_array_equal(np.fromfile(f,'<i4',4),[912101,1,len(E),ny+1])
        record=np.fromfile(f,typ,n)
    np.testing.assert_allclose(record['depth'],DX*(np.arange(n)+1),rtol=3e-12,atol=5e-14)
    fluence=record['mom'][...,0]
    assert np.isfinite(fluence).all()
    local=DG*np.einsum('ngy,g->ny',fluence,data['pooled_local']/DENSITY)
    continuous=score_planes(folder,ny,n)
    wide_cont,wide_local=remap(np.stack((continuous,local),axis=2),ny).T
    primary=old['GPU_primary_fixed']
    fixed=primary+old['GPU_primary_local101']+old['GPU_omitted_backward']+old['GPU_omitted_forward']
    ref=latest['FLUKA_Total']
    old_total=fixed+old['GPU_accepted_S0']+latest['new']
    np.testing.assert_allclose(old_total,latest['new_total'],atol=2e-13,rtol=0)
    wide_total=fixed+wide_cont+wide_local
    csvpath=out/'idd_bone230_frozen_yz31.csv'
    np.savetxt(csvpath,np.column_stack((X,ref,primary,old_total,wide_total,
               old['GPU_accepted_S0'],wide_cont,latest['new'],wide_local,old['FLUKA_accepted_outside_window'])),
               delimiter=',',comments='',fmt='%.17g',
               header='AB_depth_cm,FLUKA_total,GPU_primary_fixed,GPU_total_yz15,GPU_total_yz31,GPU_secondary_S0_yz15,GPU_secondary_S0_yz31,GPU_secondary_local101_yz15,GPU_secondary_local101_yz31,FLUKA_accepted_outside_yz15')
    np.testing.assert_array_equal(csv(csvpath)['GPU_primary_fixed'],latest['GPU_primary_fixed'])
    platform=X<18
    to_mev=lambda x:float(x[platform].sum()*DX*DENSITY)
    info=dict(scope='Bone230 C/Cprime radial pair. Only the secondary window is enlarged. Original source and published Primary are frozen. Cprime mirrors C and has the same AB IDD.',
              yz_intervals=[15,31],yz_node_counts=[16,32],yz_halfwidths_cm=[4.,31*DY/2],yz_step_cm=DY,
              plateau_gain_MeV_per_primary=dict(continuous=to_mev(wide_cont-old['GPU_accepted_S0']),
                   secondary_local101=to_mev(wide_local-latest['new']),total=to_mev(wide_total-old_total),
                   FLUKA_window_outside_diagnostic=to_mev(old['FLUKA_accepted_outside_window'])),
              comparison={key:dict(peak_AB_cm=float(X[v.argmax()]),peak_IDD=float(v.max()),
                                   peak_percent_error=float(100*(v.max()/ref.max()-1)),
                                   own_peaks=stats(v,ref),common_FLUKA_peak=stats(v,ref,ref.max()))
                         for key,v in [('yz15',old_total),('yz31',wide_total)]},
              archived_yz15_s0_remap_max_abs_IDD=remap_error,
              coefficient_sha256=digest(BASE_COEF),status_at_scoring=json.loads((out/'status.json').read_text()))
    font='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    if Path(font).exists():
        fontManager.addfont(font)
        plt.rcParams.update({'font.family':['DejaVu Sans',FontProperties(fname=font).get_name()]})
    plt.rcParams.update({'pdf.fonttype':42})
    fig,ax=plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
    fig.suptitle('Bone230 朝心高斯双束：固定 Primary，次级横向窗口 yz15 → yz31')
    ax[0,0].plot(X,ref/ref.max(),'k--',label='FLUKA Total')
    ax[1,0].plot(X,ref,'k--',label='FLUKA Total')
    for label,v,color in [('GPU yz15',old_total,'#2774a8'),('GPU yz31',wide_total,'#b35225')]:
        ax[0,0].plot(X,v/v.max(),color=color,label=label)
        ax[0,1].plot(X,100*(v/v.max()-ref/ref.max()),color=color,label=label)
        ax[1,0].plot(X,v,color=color,label=label)
    ax[1,1].plot(X,wide_total-old_total,color='#b35225',label='GPU yz31 − yz15')
    ax[1,1].plot(X,old['FLUKA_accepted_outside_window'],'--',color='#595b8a',label='FLUKA 原窗口外（同类质子）')
    ax[0,0].set(xlim=(0,40),title='Total 各自峰归 1')
    ax[0,1].set(xlim=(0,18),title='平台归一化误差',ylabel='百分点')
    ax[1,0].set(xlim=(17,24),title='未归一化峰区',ylabel='IDD (MeV·cm²/g/入射质子)')
    ax[1,1].set(xlim=(0,18),title='扩窗带来的原始剂量增量',ylabel='IDD (MeV·cm²/g/入射质子)')
    for a in ax.flat:
        a.set_xlabel('AB 深度 (cm)'); a.grid(alpha=.2); a.legend(fontsize=8)
    fig.savefig(out/'bone230_frozen_yz31_comparison.pdf')
    plt.close(fig)
    write(out/'metrics.json',info)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    print(json.dumps(report(args.output),indent=2))
