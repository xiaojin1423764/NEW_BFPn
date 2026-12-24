#!/usr/bin/env python3
"""Transport omitted ICODE 101 births from the archived GPU primary flux."""
import argparse
import json
from itertools import takewhile
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np

from fluka_reference import digest, write
from report_bone230_dual_birth_audit import EDGES, FAC, X, check_depth, integral
from run_bone230_gpu_omitted_source import CONTROL, HERE, OUT
from run_mirror_pair import CASES
from transport_bone230_reverse import RADIUS, STOPPING, read_csv, transport

RESULTS = HERE/'results'
MATERIAL = HERE.parent/'figure9/results/sigma101-material-cases-20261217/fluka/calibration/bone'
TAG_BASE = RESULTS/'bone230-dual-fixed-primary-secondary-audit/idd_fixed_primary_dual_audit.csv'
TAG_TRACKS = RESULTS/'bone230-dual-fixed-primary-proton-parent-audit/idd_proton_parent_audit.csv'
SEEDS = (2130121, 3130121)
NC_POLAR, NPHI, NANG, NY, NZ, NG = 48, 384, 13, 15, 15, 500
NA = NANG*NANG
LANES = NA*(NY+1)*(NZ+1)


def material_law():
    """Build the conditional complementary source for the exact archived operator."""
    sys.path.insert(0,str(HERE.parent/'figure9'))
    from analyze_water230_source_lineage import CENTERS, read
    from build_water230_joint_source import THETA, energy, rates
    archive = json.loads((CONTROL/'run_manifest.json').read_text())
    table = Path(archive['environment']['BFPN_JOINT_BIRTH_SOURCE'])
    if digest(table)!=archive['inputs_sha256'][str(table)]:
        raise ValueError('Archived material source table changed')
    with table.open('rb') as f:
        magic,ng,nu,nv,bands,labels = map(int,np.fromfile(f,'<i4',6))
        if (magic,ng,nu,nv,labels)!=(812303,NG,NANG,NANG,5):
            raise ValueError('Unexpected joint source dimensions')
        f.seek(4*bands*(ng*ng+nu*nv*nu*nv),1)
        actual_rates = np.fromfile(f,'<f8').reshape(NG,NA,5,2)
    samples = [read(d) for d in sorted(MATERIAL.iterdir()) if (d/'manifest.json').is_file()]
    k,cut,ek,*_ = energy(np.concatenate([d[0] for d in samples]),sum(d[3][:,1] for d in samples))
    group_energy = k*CENTERS[None,:,None]
    # Independent projection of the same annular quadrature, with the aperture
    # of the loaded binary. Keep all rejected directions, including backscatter.
    nodes = -1.+2.*(np.arange(NANG)+1)/(NANG+1)
    u,v = np.meshgrid(nodes,nodes)
    axis = np.stack((u.ravel(),v.ravel(),np.ones(NA)),axis=1)
    axis /= np.linalg.norm(axis,axis=1,keepdims=True)
    e1 = np.cross(np.tile([0.,1.,0.],(NA,1)),axis)
    e1 /= np.linalg.norm(e1,axis=1,keepdims=True)
    e2 = np.cross(axis,e1)
    phi = 2*np.pi*(np.arange(NPHI)+.5)/NPHI
    cos_phi,sin_phi = np.cos(phi),np.sin(phi)
    tangent = cos_phi[None,:,None]*e1[:,None,:]+sin_phi[None,:,None]*e2[:,None,:]
    d = np.cos(np.radians(THETA))
    mu = d[1:,None]+(d[:-1,None]-d[1:,None])*(np.arange(NC_POLAR)+.5)/NC_POLAR
    nquad = NC_POLAR*NPHI
    nband = len(mu)
    frac = np.empty((nband,NA,3))
    packed = []
    starts = np.zeros((nband,NA),dtype=np.int64)
    count = np.zeros((nband,NA),dtype=np.int64)
    last = 0
    for b in range(nband):
        c = mu[b]
        vectors = axis[:,None,None,:]*c[None,:,None,None]+tangent[:,None,:,:]*np.sqrt(1-c*c)[None,:,None,None]
        x,y,z = vectors.reshape(NA,nquad,3).transpose(2,0,1)
        fw = z>0.
        accepted = fw&(np.abs(x)<=z)&(np.abs(y)<=z)
        frac[b,:,0] = fw.mean(axis=1)
        frac[b,:,1] = accepted.mean(axis=1)
        frac[b,:,2] = 0.  # not needed for rate categories
        for a in range(NA):
            q = np.flatnonzero(~accepted[a]).astype(np.int16)
            starts[b,a],count[b,a] = last,len(q)
            last += len(q)
            packed.append(q)
    rebuilt = rates(k,cut,ek,frac)
    np.testing.assert_allclose(rebuilt,actual_rates,rtol=2e-12,atol=2e-13,
                               err_msg='Full archive does not match material kernel complement')
    bands_weight = (count/nquad)[:,None,:]*ek[:,:,None]
    bands_cdf = np.cumsum(bands_weight.transpose(1,2,0),axis=-1)
    np.testing.assert_allclose(bands_cdf[:,:,-1],actual_rates[:,:,2,1]+actual_rates[:,:,3,1],rtol=2e-12,atol=2e-13)
    return dict(bands_cdf=bands_cdf,energy_cdf=np.cumsum(group_energy.transpose(0,2,1),axis=-1),
                nodes=CENTERS,axis=axis,tangent=tangent,mu=mu,starts=starts,count=count,packed=np.concatenate(packed),
                checks=dict(archive_joint_sha256=digest(table),max_rate_abs_error=float(np.max(abs(rebuilt-actual_rates))),
                            direction_nodes=NA,energy_groups=NG,angular_aperture=[-1,1],quadrature_per_band=[NC_POLAR,NPHI]))


def read_parents(root, certified_prefix=False):
    folder = root/'gpu_C'
    path = folder/'omitted_source_parents.bin'
    status = json.loads((root/'status.json').read_text())
    if not certified_prefix and (status['state']!='complete' or not status['primary_and_forward_scores_verified']
                                  or digest(path)!=status['sample_sha256']):
        raise ValueError('GPU tap has not verified completion')
    if certified_prefix and status['state'] not in ('gpu','verifying','complete'):
        raise ValueError('GPU tap is not active')
    with path.open('rb') as f:
        tag,nrep,nstrata,ntotal = map(int,np.fromfile(f,'<i4',4))
        if (tag,nrep,ntotal)!=(814203,2,NG*LANES):
            raise ValueError('Unexpected sample header')
        rows = np.fromfile(f,np.dtype([('energy','<f8'),('ids','<i4',(nrep,nstrata))]),count=2200 if certified_prefix else -1)
    ledger = read_csv((CONTROL if certified_prefix else folder)/'joint_birth_ledger.csv')
    if len(rows)!=(2200 if certified_prefix else 4000) or not (len(ledger)==4000 and np.all(ledger['call']==np.arange(4000))):
        raise ValueError('Parent sample stream does not cover the requested depth')
    expected = ledger['dx_cm']*(ledger['backward_E']+ledger['outside_chart_E'])
    np.testing.assert_allclose(rows['energy'],expected[:len(rows)],atol=2e-14,rtol=6e-12)
    tail = float(expected[len(rows):].sum())
    if tail>2e-9:
        raise ValueError(f'Unsampled omitted-source energy tail is too large: {tail}')
    if certified_prefix:
        max_depth = .02*len(rows)/2
        for name in ('sphere_dose_primary_loss_once_planes.csv','sphere_dose_source_aware_planes.csv'):
            def prefix(p):
                with p.open() as lines:
                    next(lines)
                    return np.loadtxt(takewhile(lambda row: float(row.split(',',1)[0])<=max_depth+1e-11,lines),delimiter=',')
            a,b = prefix(CONTROL/name),prefix(folder/name)
            np.testing.assert_array_equal(a[:,:3],b[:,:3])
            np.testing.assert_allclose(a[:,3:],b[:,3:],atol=1e-10,rtol=2e-11)
    keep = rows['energy']>0
    if np.any(rows['ids'][~keep]!=-1) or np.any(rows['ids'][keep]<0) or np.any(rows['ids'][keep]>=ntotal):
        raise ValueError('Unexpected sampling index')
    # Coupled Strang energy stages act at the start and end of each spatial step.
    dx = 40./(len(ledger)//2)
    depth = dx*((np.arange(len(rows))+1)//2)
    scope = dict(last_sampled_beam_depth_cm=float(depth[-1]), leftover_birth_energy_upper_bound_MeV_per_proton=tail,
                 leftover_absolute_IDD_in_any_AB_bin_upper_bound=tail/FAC)
    return rows[keep],depth[keep],ledger,scope


def sample_children(parents, depth, model, replica):
    rng = np.random.default_rng(SEEDS[replica])
    inds = parents['ids'][:,replica,:]
    nstrata = inds.shape[1]
    ids = inds.reshape(-1)
    e,alpha = ids//LANES,ids%NA
    cell = (ids%LANES)//NA
    cdf = model['bands_cdf'][e,alpha]
    goal = cdf[:,-1]*rng.random(len(ids))
    band = (cdf<=goal[:,None]).sum(axis=1)
    if np.any(band==cdf.shape[1]):
        raise ValueError('Sampled parent has no omitted-source rate')
    # Energy-weighted child draw within the selected angular annulus.
    keys = band*NG+e
    order = np.argsort(keys,kind='stable')
    groups,start,counts = np.unique(keys[order],return_index=True,return_counts=True)
    eg = np.empty(len(ids),dtype=np.int32)
    sample = rng.random(len(ids))
    for key,l,n in zip(groups,start,counts):
        use = order[l:l+n]
        c = model['energy_cdf'][key//NG,key%NG]
        eg[use] = np.searchsorted(c,c[-1]*sample[use],side='right')
    kinetic = model['nodes'][eg]
    count = model['count'][band,alpha]
    if np.any(count==0):
        raise ValueError('Selected an annulus with no omitted direction')
    q = model['packed'][model['starts'][band,alpha]+(count*rng.random(len(ids))).astype(np.int64)]
    mu = model['mu'][band,q//NPHI]
    omega = model['axis'][alpha]*mu[:,None]+model['tangent'][alpha,q%NPHI]*np.sqrt(1.-mu*mu)[:,None]
    back = omega[:,2]<=0
    if np.any((~back)&(np.max(abs(omega[:,:2]),axis=1)<=omega[:,2])):
        raise ValueError('Omitted-source pass included an already-transported source')
    geo = CASES['radial'][0]
    s = np.repeat(depth,nstrata)
    y,z = ((cell%(NY+1)-NY/2)*(8./NY),(cell//(NY+1)-NZ/2)*(8./NZ))
    local = np.column_stack((s,y,z))
    xyz = geo.to_world(local)[:,[1,2,0]]
    directions = (omega[:,[2,0,1]]@geo.rotation.T)[:,[1,2,0]]
    w = np.repeat(parents['energy']/nstrata,nstrata)/kinetic
    np.testing.assert_allclose(w@kinetic,parents['energy'].sum(),rtol=2e-13,atol=1e-11)
    return xyz,directions,kinetic,w,back


def score_source(root,model,certified_prefix=False):
    parents,depth,ledger,prefix_scope = read_parents(root,certified_prefix)
    stopping = read_csv(STOPPING)
    tables,stats = [],[]
    for rep in range(len(SEEDS)):
        xyz,direction,kinetic,w,back = sample_children(parents,depth,model,rep)
        fields,ledgers = {},{}
        for name,group in (('backward',back),('rejected_forward',~back)):
            deposit,escape = transport(xyz[group],direction[group],kinetic[group],w[group],
                                        stopping['energy_MeV'],stopping['stopping_MeV_per_cm'],EDGES,RADIUS)
            fields[name] = deposit/FAC
            born = kinetic[group]@w[group]
            np.testing.assert_allclose(deposit.sum()+escape,born,atol=2e-10,rtol=2e-12)
            ledgers[name] = dict(sampled_particles=int(group.sum()), born_MeV_per_proton=float(born),
                                 deposited_MeV_per_proton=float(deposit.sum()),escape_MeV_per_proton=escape,
                                 deposited_0_18_MeV_per_proton=integral(fields[name],X<18))
        stats.append(ledgers)
        tables.append(fields)
        print(f'Transported GPU parent replica {rep+1} with {len(w)} samples',flush=True)
    expected = {label:float(ledger[k]@ledger['dx_cm']) for label,k in (
                ('backward','backward_E'),('rejected_forward','outside_chart_E'))}
    return tables,stats,expected,prefix_scope


def report(root,model,certified_prefix=False):
    tables,stats,expected,prefix_scope = score_source(root,model,certified_prefix)
    out = root/'certified_prefix' if certified_prefix else root
    out.mkdir(exist_ok=True)
    base = read_csv(TAG_BASE)
    tag = read_csv(TAG_TRACKS)
    fixed_reference = read_csv(CONTROL/'idd_source_aware.csv')
    for arr in (base,tag,fixed_reference): check_depth(arr['AB_depth_cm'])
    np.testing.assert_array_equal(base['GPU_primary_fixed'],fixed_reference['baseline_primary'])
    np.testing.assert_array_equal(base['FLUKA_DOSE'],tag['FLUKA_total'])
    ref, before, fixed = [base[k] for k in ('FLUKA_DOSE','desktop_total','fixed_primary_local101')]
    nonp = base['FLUKA_nonproton_delta_off']
    back,fw = [np.mean([d[k] for d in tables],axis=0) for k in ('backward','rejected_forward')]
    delta = back+fw
    matched = tag['correct_aperture_hybrid']
    fltrack_addend = tag['tagged_FLUKA_instead_of_CSDA']-fixed-nonp
    total_variants = dict(desktop_total=before,fixed_local101=fixed,gpu_source_only=fixed+delta,
                          gpu_source_plus_FLUKA_nonproton=fixed+delta+nonp,FLUKA_birth_source_reference_plus_FLUKA_nonproton=matched)
    def metric(z,mask):
        raw = z-ref
        norm = 100*(z/z.max()-ref/ref.max())
        return dict(raw_integral_gap_MeV_per_proton=integral(raw,mask),norm_mae_pp=float(np.mean(abs(norm[mask]))),
                    norm_rmse_pp=float(np.sqrt(np.mean(norm[mask]**2))),norm_max_pp=float(np.max(abs(norm[mask]))))
    def summary(z):
        return dict(plateau=metric(z,X<18),whole=metric(z,X<40),summit=metric(z,(X>=18)&(X<23)),
                    peak_bias_pct=float(100*(z.max()/ref.max()-1)))
    scope = ('GPU-source CSDA reconstructs direct omitted ICODE 101 proton births from frozen GPU primary flux and prior material kernel. '
             'No FLUKA sphere births feed this source. The pre-existing local 101 scoring uses a FLUKA-calibrated table. '
             'The separately labeled FLUKA nonproton addend is same-geometry reference dose used only as a diagnostic.')
    result = dict(scope=scope,material_kernel_control=model['checks'],source_seeds=list(SEEDS),
        GPU_original_omitted_birth_energy_MeV_per_proton=expected,ray_ledgers=stats,sampling_depth=prefix_scope,
        birth_averaging='Two independently stratified draws of the same rate, averaged with equal weight; no fit to IDD.',
        ray_transport='3D straight-ray CSDA with spherical exit, AB segment deposition and unrestricted PBONE stopping; no scattering or further reactions.',
        omitted_proton_0_18_MeV_per_proton=dict(GPU_source=integral(delta,X<18),GPU_backward=integral(back,X<18),
            GPU_rejected_forward=integral(fw,X<18),matched_FLUKA_birth_CSDA=integral(matched-fixed-nonp,X<18),
            same_FLUKA_tagged_tracks=integral(fltrack_addend,X<18),
            replica_GPU=[integral(sum(v.values()),X<18) for v in tables]),
        replica_plateau=[metric(fixed+sum(v.values())+nonp,X<18) for v in tables],metrics={k:summary(v) for k,v in total_variants.items()})
    write(out/'metrics.json',result)
    cols = dict(AB_depth_cm=X,GPU_primary_fixed=base['GPU_primary_fixed'],FLUKA_Total=ref,GPU_omitted_backward=back,
                GPU_omitted_forward=fw,FLUKA_omitted_direct=fltrack_addend,FLUKA_nonproton_delta_off=nonp,**total_variants)
    np.savetxt(out/'idd_gpu_omitted_source.csv',np.column_stack(list(cols.values())),delimiter=',',comments='',header=','.join(cols))
    with PdfPages(out/'bone230_dual_gpu_omitted_source.pdf') as pdf:
        fig,axs = plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
        fig.suptitle('Bone230 radial beams: omitted-angle protons generated by frozen GPU primary')
        for label,z,c,ls in (('FLUKA total',ref,'black','-'),('Desktop total',before,'#a65026','--'),
            ('GPU missing angles only',fixed+delta,'#2166ac','-'),('GPU angles + FLUKA nonproton diagnostic',fixed+delta+nonp,'#14815d','-')):
            axs[0,0].plot(X,z/z.max(),label=label,c=c,ls=ls,lw=1.1)
            if label!='FLUKA total':
                axs[0,1].plot(X,100*(z/z.max()-ref/ref.max()),label=label,c=c,ls=ls,lw=1.1)
        axs[0,0].set(title='Total IDD: own-peak normalization',ylabel='Dose / own peak')
        axs[0,1].axhline(0,color='black',lw=.6)
        axs[0,1].set(title='Normalized Total error, plateau',ylabel='GPU minus FLUKA (pp)',xlim=(0,18))
        for label,z in (('GPU sources, CSDA',delta),('FLUKA tagged tracks',fltrack_addend),('GPU backward',back),('GPU rejected forward',fw)):
            axs[1,0].plot(X,z,label=label,lw=1)
        axs[1,0].set(title='Omitted direct ICODE 101 dose',xlim=(0,25),ylabel='MeV cm²/g per incident proton')
        for label,z,c,ls in (('FLUKA total',ref,'black','-'),('Desktop total',before,'#a65026','--'),
            ('GPU missing angles only',fixed+delta,'#2166ac','-'),('GPU angles + FLUKA nonproton diagnostic',fixed+delta+nonp,'#14815d','-')):
            axs[1,1].plot(X,z,label=label,c=c,ls=ls,lw=1.1)
        axs[1,1].set(title='Absolute total dose',ylabel='MeV cm²/g per incident proton')
        for ax in axs.flat:
            ax.set_xlabel('AB depth (cm)'); ax.grid(alpha=.25); ax.legend(fontsize=7)
        pdf.savefig(fig)
        fig.savefig(out/'bone230_dual_gpu_omitted_source.png',dpi=170)
        plt.close(fig)
    print(json.dumps(result,indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--verify-material-only',action='store_true')
    p.add_argument('--certified-prefix',action='store_true',help='Use first 22 beam cm; bound remaining births from the archive')
    args = p.parse_args()
    model = material_law()
    if args.verify_material_only:
        print(json.dumps(model['checks'],indent=2))
    else:
        report(args.output.resolve(),model,args.certified_prefix)


if __name__=='__main__':
    main()
