#!/usr/bin/env python3
"""Replace the in-chart secondary collision dose using independent PBONE path statistics."""
import argparse
import csv as csvlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

from audit_bone230_core_implementation import DG, DX, DENSITY, E, RUN, csv, digest
from fluka_reference import write
from run_bone_secondary_reaction_calibration import SEEDS
from run_bone230_secondary_reaction_moments import OUT
from run_sphere import ab_bin_fractions, SphereGeometry
from report_bone230_secondary_score_split import OUT as SPLIT, X, integrate, score, depth_check

CHANNELS=('local','gen_p_N','gen_p_E','gen_n_E','gen_gamma_E','gen_other_E')


def reduce_events(folder):
    m=json.loads((folder/'status.json').read_text())
    assert m['state']=='complete'
    assert all(digest(folder/k)==v for k,v in m['sha256'].items())
    iso=np.loadtxt(folder/'cal001_REACTIONS.csv',delimiter=',',skiprows=1)
    path=csv(folder/'cal001_PATH.csv')
    np.testing.assert_allclose(path['energy_MeV'],E,rtol=0,atol=1e-12)
    assert np.isfinite(iso).all() and np.min(iso[:,5:])>=0 and np.min(iso[:,5])>0
    group=np.floor((iso[:,4]-1.)/DG).astype(int)
    assert np.all((group>=0)&(group<len(E)))
    # Exact same history/position encoding is used by the two FLUKA entries.
    # No energy from GENSTK is counted as deposited by this join.
    pos={tuple(r[:4]):i for i,r in enumerate(iso)}
    assert len(pos)==len(iso)
    local=np.zeros(len(iso))
    by_code={}
    histories=set(iso[:,0].astype(int))
    with (folder/'cal001_LOCAL.csv').open() as file:
        next(file)
        for row in csvlib.reader(file):
            n=int(row[0])
            if n not in histories:
                continue
            idx=pos.get((n,float(row[1]),float(row[2]),float(row[3])))
            if idx is None:
                continue
            energy=float(row[7])  # RULL*WTRACK; already weighted.
            assert np.isfinite(energy) and energy>=0
            local[idx]+=energy
            code=int(row[4]); by_code[code]=by_code.get(code,0.)+energy
    assert np.count_nonzero(local)>0 and np.count_nonzero(local)<len(iso)
    values=np.column_stack((np.ones(len(iso)),iso[:,5],local,iso[:,6:]))
    b=np.stack([np.bincount(group,weights=v,minlength=len(E)) for v in values.T],axis=1)
    result=np.column_stack((path['weighted_path_cm'],b))
    return result,dict(history_count=m['histories'],events=int(len(iso)),weighted_path_total=float(result[:,0].sum()),
        events_with_local=int(np.count_nonzero(local)),local_MeV_sum=float(local.sum()),matched_ENDRAW_code_MeV=by_code)


def calibration(out):
    target=out/'secondary_reaction_coefficients.csv'
    calib=out/'calibration'
    stats=[]; samples=[]
    paths={str(seed):json.loads((calib/str(seed)/'status.json').read_text()) for seed in SEEDS}
    meta=out/'calibration_summary.json'
    if target.is_file() and meta.is_file():
        old=json.loads(meta.read_text())
        if old['fluka_run_status']==paths and old.get('number_reduction_sha256')==digest(__file__) and old['all_seed_coefficients_sha256']==digest(target):
            return target
    for seed in SEEDS:
        values,diagnostic=reduce_events(calib/str(seed))
        stats.append(diagnostic); samples.append(values)
    # Bin low-statistics tail by pooling 20 original energy groups. Interpolate
    # piecewise linearly between band centres, then hold the measured edge
    # value over the unresolved half bands. No IDD-derived normalization.
    ncols=samples[0].shape[1]
    mix=np.stack([*samples,np.sum(samples,axis=0)])
    coarse=mix.reshape(len(SEEDS)+1,25,20,ncols).sum(axis=2)
    mid=E.reshape(25,20).mean(axis=1)
    group_matrix=[E]; names=['energy_MeV']
    for label,one in zip((*map(str,SEEDS),'pooled'),coarse):
        use=(one[:,0]>0)&(mid<250.)
        assert np.count_nonzero(use)==24 and np.all(one[use,0]>0)
        rates=one[use,2:]/one[use,0,None]
        assert rates.max()>0 and np.all(rates>=0)
        for key,column in zip(('sigma101_cm_inverse',*CHANNELS),rates.T):
            names.append(f'{label}_{key}')
            group_matrix.append(np.interp(E,mid[use],column))
    np.savetxt(target,np.column_stack(group_matrix),delimiter=',',comments='',header=','.join(names),fmt='%.17g')
    pooled=coarse[-1]
    cols=('band_mid_MeV','path_cm','events','weighted_events','local_MeV','gen_p_N','gen_p_E','gen_n_E','gen_gamma_E','gen_other_E')
    np.savetxt(out/'secondary_reaction_material_bands.csv',np.column_stack((mid,pooled)),delimiter=',',comments='',header=','.join(cols),fmt='%.17g')
    write(meta,dict(fluka_run_status=paths,seed_diagnostics=dict(zip(map(str,SEEDS),stats)),number_reduction_sha256=digest(__file__),
        all_seed_coefficients_sha256=digest(target),rate_definition='sum of collision-local ENDRAW energy per weighted incident proton path in homogeneous PBONE; GENSTK birth energy rates are separate diagnostics, not dose',
        coarse_bins='20 fine groups; last pooled bin with midpoint above the beam is excluded; the interpolation uses band centres 6.18 to 244.46 MeV and holds the edges constant within simulated support'))
    return target


def remap_weights(n,depth,geometry):
    tr=np.linspace(-4,4,16)
    dx=np.arange(len(X)+1)*DX
    weights=np.stack([ab_bin_fractions(geometry,max(0.,s-DX),s,tr,8/15,dx) for s in depth])
    assert weights.shape==(n,len(tr),len(X))
    return weights


def evaluate(out,coef,prefix):
    replay=out/'replay'
    archive=csv(RUN/'sigma101_coefficients.csv')
    tpath=replay/'gpu_C/secondary_reaction_moments.bin'
    status=json.loads((replay/'status.json').read_text())
    if not prefix:
        assert status['state']=='complete' and status['primary_and_secondary_scores_verified']
        assert digest(tpath)==status['moment_sha256']
    data=csv(coef)
    # numpy sanitizes names beginning with a digit only when they are Python
    # syntax, not when accessing a structured array by string.
    np.testing.assert_allclose(data['energy_MeV'],E,atol=1e-12,rtol=0)
    typ=np.dtype([('depth','<f8'),('mom','<f8',(len(E),16,2))])
    n=(tpath.stat().st_size-16)//typ.itemsize
    if prefix:
        n=min(n,950)
        assert n==950, 'Need 19 cm of complete beam-depth slabs for the AB 0–18 cm audit'
    else:
        assert n==2000
    with tpath.open('rb') as binary:
        np.testing.assert_array_equal(np.fromfile(binary,'<i4',4),[912101,1,500,16])
        slab=np.fromfile(binary,typ,n)
    depth=slab['depth']; moment=slab['mom']; del slab
    np.testing.assert_allclose(depth, DX*(np.arange(n)+1),rtol=1e-12,atol=1e-14)
    assert np.isfinite(moment).all()
    cols=('old','new',*(f'seed_{s}' for s in SEEDS),*CHANNELS[1:])
    # m0 and m1 already contain angle, density-free and transverse quadrature.
    m0,m1=moment[...,0],moment[...,1]
    old=archive['secondary_loss']
    rows=[DG*np.einsum('ngy,g->ny',m0,E*old/DENSITY)+DG**2/6*np.einsum('ngy,g->ny',m1,old/DENSITY)]
    for col in ('pooled_local',*(f'{seed}_local' for seed in SEEDS),*(f'pooled_{c}' for c in CHANNELS[1:])):
        rows.append(DG*np.einsum('ngy,g->ny',m0,data[col]/DENSITY))
    rows=np.stack(rows,axis=2)
    geometry=SphereGeometry(20.,10.,0.)
    # For this AB axis, Z has coefficient zero. The y-binned fluence moments
    # are sufficient to recover the fully resolved plane-overlap remap.
    w=remap_weights(n,depth,geometry)
    assert np.all((w.sum(axis=2)>.999999999) | (np.abs(rows).max(axis=2)<1e-12))
    ab=np.einsum('nyx,nyc->xc',w,rows,optimize=True)
    np.testing.assert_allclose(ab.sum(axis=0),rows.sum(axis=(0,1)),rtol=1e-9,atol=1e-10)
    mask=X<18 if prefix else X<40
    if prefix:
        first_unread_ab=geometry.source[0]+20+geometry.rotation[0,0]*depth[-1]-abs(geometry.rotation[0,1])*(4+4/15)
        assert first_unread_ab>18
    split=csv(SPLIT/'idd_secondary_score_split.csv')
    depth_check(split['AB_depth_cm'])
    np.testing.assert_allclose(ab[mask,0],split['GPU_old_secondary_Ls'][mask],atol=2e-8,rtol=0)
    old_idd=split['with_omitted_keep_Ls']; ref=split['FLUKA_Total']
    curves=split['with_omitted_without_Ls'][:,None]+ab[:,1:4]
    old_gap=integrate(old_idd-ref)
    new_gap=[integrate(a-ref) for a in curves.T]
    tail=np.abs(m0)*DG*DX
    fit_lo,fit_hi=6.18,244.46+1e-9
    subtotal=dict(plateau_0_18=dict(old_Ls_MeV_per_primary=integrate(ab[:,0]), new_local101_MeV_per_primary=integrate(ab[:,1]),
        seeds_local101_MeV_per_primary={str(s):integrate(ab[:,k+2]) for k,s in enumerate(SEEDS)},
        outgoing_GENSTK_material_diagnostic={key:integrate(ab[:,i+4]) for i,key in enumerate(CHANNELS[1:])},
        old_total_gap_MeV_per_primary=old_gap,new_total_gap_MeV_per_primary=new_gap[0]),
        reproduced_old_Ls_max_abs_IDD=float(np.max(abs(ab[mask,0]-split['GPU_old_secondary_Ls'][mask]))),
        track_exposure_absolute_cm_per_primary_outside_interpolating_centres=dict(below=float(tail[:,E<fit_lo,:].sum()),above=float(tail[:,E>fit_hi,:].sum())),
        frozen_transport=True,scope='Replaces only the archived GPU in-chart secondary local dose Ls; omitted-angle CSDA does not model additional reactions. Outgoing products diagnostic only; frozen secondary transport still uses old sigma_c,t.',
        prefix_verified_AB_0_18=prefix,beam_planes_read=n,coefficient_sha256=digest(coef))
    if prefix:
        write(out/'prefix_plateau_metrics.json',subtotal)
        return subtotal
    subtotal['peak_normalized_comparison']={name:{reg:score(val,ref,mask) for reg,mask in
        [('plateau_0_18',X<18),('whole_0_40',X<40),('peak_18_23',(X>=18)&(X<23))]}
        for name,val in [('desktop',split['desktop_total']),('old_Ls',old_idd),('no_Ls',split['with_omitted_without_Ls']),('new_local101',curves[:,0])]}
    series=dict(AB_depth_cm=split['AB_depth_cm'],GPU_primary_fixed=split['GPU_primary_fixed'],FLUKA_Total=ref,
                desktop_total=split['desktop_total'],with_old_secondary_Ls=old_idd,without_old_Ls=split['with_omitted_without_Ls'],
                **dict(zip(cols,ab.T)),new_total=curves[:,0],seed1_total=curves[:,1],seed2_total=curves[:,2])
    output=out/'idd_secondary_reaction_replacement.csv'
    np.savetxt(output,np.column_stack(tuple(series.values())),delimiter=',',comments='',header=','.join(series),fmt='%.17g')
    np.testing.assert_array_equal(csv(output)['GPU_primary_fixed'],split['GPU_primary_fixed'])
    font='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    fontManager.addfont(font)
    plt.rcParams.update({'font.family':['DejaVu Sans',FontProperties(fname=font).get_name()],'pdf.fonttype':42})
    fig,ax=plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
    fig.suptitle('Bone230 朝心双束：用独立骨材料标定替换次级移除计分')
    ax[0,0].plot(X,ref/ref.max(),'k--',label='FLUKA Total')
    for labels,v,c in [('桌面 Total',split['desktop_total'],'#7f7f7f'),('补漏角，旧次级计分',old_idd,'#247ba0'),('补漏角，新局部反应计分',curves[:,0],'#b35225')]:
        ax[0,0].plot(X,v/v.max(),label=labels,color=c)
        ax[0,1].plot(X,100*(v/v.max()-ref/ref.max()),label=labels,color=c)
    ax[0,0].set(xlim=(0,40),title='Total：各自峰归 1')
    ax[0,1].set(xlim=(0,18),title='0–18 cm 归一化误差',ylabel='百分点')
    ax[1,0].plot(X,ab[:,0],color='#247ba0',label='旧：全部移除动能计在碰撞点')
    ax[1,0].plot(X,ab[:,1],color='#b35225',label='新：仅碰撞点实际沉积')
    ax[1,0].set(xlim=(0,24),title='次级质子核反应局部计分',ylabel='IDD (MeV·cm²/g / 入射质子)')
    ax[1,1].plot(E,data['pooled_local'],color='#b35225',label='实际局部沉积')
    ax[1,1].plot(E,E*old,color='#247ba0',label='旧移除能量矩系数')
    ax[1,1].plot(E,data['pooled_gen_p_E'],color='#628a48',label='出生质子动能（未计为剂量）')
    ax[1,1].set(xlim=(0,250),title='独立材料标定及旧系数',xlabel='母质子能量 (MeV)',ylabel='MeV/cm')
    for j,col in enumerate(ax.flat):
        if j!=3: col.set_xlabel('AB 深度 (cm)')
        col.grid(alpha=.22); col.legend(fontsize=8)
    fig.savefig(out/'bone230_secondary_reaction_replacement.pdf')
    plt.close(fig)
    write(out/'metrics.json',subtotal)
    return subtotal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    meth=p.add_mutually_exclusive_group()
    meth.add_argument('--calibrate-only',action='store_true')
    meth.add_argument('--prefix',action='store_true')
    meth.add_argument('--wait-for-replay',action='store_true')
    args=p.parse_args()
    file=calibration(args.output)
    if args.wait_for_replay:
        replay=args.output/'replay'
        moment=replay/'gpu_C/secondary_reaction_moments.bin'
        prefix_done=False
        report_state=args.output/'report_status.json'
        try:
            while True:
                state=json.loads((replay/'status.json').read_text())
                if state['state']=='failed':
                    raise RuntimeError(state['error'])
                if not prefix_done and moment.is_file() and moment.stat().st_size>=16+950*(8+2*8*500*16):
                    write(report_state,dict(state='scoring_prefix'))
                    evaluate(args.output,file,True)
                    prefix_done=True
                if state['state']=='complete':
                    write(report_state,dict(state='scoring_full'))
                    print(json.dumps(evaluate(args.output,file,False),indent=2))
                    write(report_state,dict(state='complete'))
                    return
                write(report_state,dict(state='waiting_for_replay',prefix_plateau_complete=prefix_done))
                time.sleep(5.)
        except Exception as exc:
            write(report_state,dict(state='failed',error=repr(exc)))
            raise
    elif not args.calibrate_only:
        print(json.dumps(evaluate(args.output,file,args.prefix),indent=2))


if __name__=='__main__':
    main()
