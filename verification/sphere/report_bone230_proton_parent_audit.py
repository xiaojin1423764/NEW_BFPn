#!/usr/bin/env python3
"""Check the archived source's true angular cutoff and resolve other-proton dose."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

import report_bone230_dual_birth_audit as prev
from fluka_reference import digest, write
from run_bone230_dual_birth_audit import RESULTS, SIDES
from transport_bone230_reverse import STOPPING, read_csv

HERE = Path(__file__).resolve().parent
OUT = RESULTS/'bone230-dual-fixed-primary-proton-parent-audit'
TAG_AUDIT = RESULTS/'bone230-dual-fixed-primary-secondary-audit'
GPU = prev.DESKTOP_DATA.parent
CALIBRATION = HERE.parent/'figure9/results/sigma101-material-cases-20261217/fluka/calibration/bone'
OMITTED = ('clamped', 'outside_source', 'backward')  # names from previous geometric labels, not archive acceptance
MASK = prev.X < 18
DZ_RHO = prev.FAC


def validate_archived_table():
    """Reproduce central axial entries of the exact loaded binary from material samples."""
    sys.path.insert(0,str(HERE.parent/'figure9'))
    from analyze_water230_source_lineage import read, CENTERS
    from build_water230_joint_source import energy, rates, THETA
    run = json.loads((GPU/'run_manifest.json').read_text())
    file = Path(run['environment']['BFPN_JOINT_BIRTH_SOURCE'])
    checksum = digest(file)
    if checksum!=run['inputs_sha256'][str(file)]:
        raise ValueError('Archive did not load this table')
    with file.open('rb') as f:
        magic,ng,nu,nv,bands,classes = np.fromfile(f,dtype='<i4',count=6)
        if (magic,ng,nu,nv,classes)!=(812303,500,13,13,5):
            raise ValueError('Unexpected table dimensions')
        f.seek(4*int(bands*(ng*ng+nu*nv*nu*nv)),1)
        actual = np.fromfile(f,dtype='<f8').reshape(ng,nu*nv,classes,2)[:,nu*nv//2]
    cases = [read(d) for d in sorted(CALIBRATION.iterdir()) if (d/'manifest.json').exists()]
    k,cut,ek,*_ = energy(np.concatenate([c[0] for c in cases]),sum(c[3][:,1] for c in cases))
    # At axial incidence the annular direction is (sin theta cos phi, sin theta sin phi, cos theta).
    nc,nphi = 48,384
    bounds = np.cos(np.deg2rad(THETA))
    mu = bounds[1:,None]+(bounds[:-1,None]-bounds[1:,None])*(np.arange(nc)+.5)/nc
    phi = (np.arange(nphi)+.5)*2*np.pi/nphi
    xy = np.maximum(abs(np.cos(phi)),abs(np.sin(phi)))[None,None,:]*np.sqrt(1-mu[:,:,None]**2)
    fw = np.broadcast_to(mu[:,:,None]>0,xy.shape)
    idx = np.argmin(abs(CENTERS-230))
    checks = {}
    for limit in (1.,2.):
        accepted = fw&(xy<=limit*mu[:,:,None])
        frac = np.column_stack((fw.mean(axis=(1,2)),accepted.mean(axis=(1,2)),np.zeros(len(bounds)-1)))[:,None,:]
        rebuilt = rates(k,cut,ek,frac)[:,0]
        checks[str(limit)] = dict(max_abs_coefficient_diff=float(np.max(abs(rebuilt-actual))),
            accepted_energy_fraction_near_230=float(rebuilt[idx,4,1]/rebuilt[idx,0,1]))
    if not checks['1.0']['max_abs_coefficient_diff']<1e-12 or checks['2.0']['max_abs_coefficient_diff']<.01:
        raise ValueError(f'Archive aperture cannot be identified: {checks}')
    return dict(path=str(file),sha256=checksum,central_energy_groups=int(ng), aperture_check=checks)


def load_other(root):
    curves = defaultdict(lambda:np.zeros((4,prev.NBINS)))
    stats = defaultdict(lambda:np.zeros(2))
    untagged = np.zeros(prev.NBINS)
    histories = 0
    for side in SIDES:
        new = root/'matched'/side
        old = TAG_AUDIT/'matched'/side
        status = json.loads((new/'status.json').read_text())
        assert status['state']=='complete' and status['default_scores_identical']
        histories += status['cycles']*status['histories_per_cycle']
        for i in range(1,status['cycles']+1):
            prefix = f'sphere{i:03d}'
            g = read_csv(new/f'{prefix}_GROUP_SCORES.csv')
            orig = read_csv(old/f'{prefix}_GROUP_SCORES.csv')
            keys = read_csv(new/f'{prefix}_OTHER_KEYS.csv')
            columns = ('deposit_inside_MeV','deposit_outside_MeV','endpoint_inside_MeV','endpoint_outside_MeV')
            def selected(group):
                mask = g['group']==group
                prev.check_depth(g['depth_cm'][mask])
                return np.vstack([g[n][mask] for n in columns])
            for group in range(1,7):
                before = np.vstack([orig[n][orig['group']==group] for n in columns[:2]])
                np.testing.assert_array_equal(selected(group)[:2], before)
            none = selected(0)[:2].sum(axis=0)
            untagged += none
            resolved = none.copy()
            for row in keys:
                label = tuple(int(row[n]) for n in ('process','parent_pid','parent_primary'))
                components = selected(row['group'])
                curves[label] += components
                stats[label] += [row['weighted_births'],row['birth_MeV']]
                resolved += components[:2].sum(axis=0)
            before = sum(orig[n][orig['group']==0] for n in columns[:2])
            np.testing.assert_allclose(resolved,before,atol=2e-9,rtol=2e-13)
    return {n:v/(histories*DZ_RHO) for n,v in curves.items()}, {n:v/histories for n,v in stats.items()}, untagged/(histories*DZ_RHO)


def report(root):
    aperture = validate_archived_table()
    curves, stats, untagged = load_other(root)
    if np.any(abs(untagged)>1e-12):
        raise ValueError('Unresolved other-proton dose remains')
    stop = read_csv(STOPPING)
    a,b = [prev.read_side(TAG_AUDIT,side,stop,dropped=OMITTED) for side in SIDES]
    fl, csda, spatial = [prev.average(a[i],b[i]) for i in range(3)]
    d = read_csv(TAG_AUDIT/'idd_fixed_primary_dual_audit.csv')
    gpu = read_csv(prev.DESKTOP_DATA)
    prev.check_depth(d['AB_depth_cm'])
    np.testing.assert_array_equal(d['GPU_primary_fixed'],gpu['baseline_primary'])
    np.testing.assert_allclose(sum(v[:2].sum(axis=0) for v in curves.values()),fl['other_protons'],atol=5e-13,rtol=2e-12)
    ref, fixed, nonp, gpu_sec = [d[k] for k in ('FLUKA_DOSE','fixed_primary_local101','FLUKA_nonproton_delta_off','GPU_transported_secondary')]
    prior = d['csda_omitted_angles_plus_nonproton']
    angular = fixed+sum(csda.values())+nonp
    exact_angular = fixed+sum(fl[n] for n in OMITTED)+nonp
    with_other = angular+fl['other_protons']
    candidates = dict(desktop_total=d['desktop_total'],previous_hybrid=prior,correct_aperture_hybrid=angular,
        tagged_FLUKA_instead_of_CSDA=exact_angular,correct_aperture_plus_FLUKA_other_protons=with_other)
    I = lambda z: prev.integral(z,MASK)
    def measure(z,mask):
        diff = 100*(z/z.max()-ref/ref.max())
        return dict(raw_gap_MeV_per_proton=prev.integral(z-ref,mask),norm_mae_pp=float(np.mean(abs(diff[mask]))),
            norm_rmse_pp=float(np.sqrt(np.mean(diff[mask]**2))),norm_max_pp=float(np.max(abs(diff[mask]))))
    upstream = read_csv(GPU/'joint_birth_ledger.csv')
    gpu_src = {k:float(upstream[k]@upstream['dx_cm']) for k in ('transported_E','outside_chart_E','backward_E','all_E')}
    fl_src = prev.average(a[3]['birth_MeV_per_incident'],b[3]['birth_MeV_per_incident'])
    sorted_keys = sorted(curves,key=lambda k:-I(curves[k][:2].sum(axis=0)))
    result = dict(archived_source_table=aperture, acceptance_limit=1.,
        plateau_supported_secondary=dict(GPU=I(gpu_sec),FLUKA_same_direction_full_sphere=I(fl['inner']),
            FLUKA_same_direction_window=I(fl['inner']-spatial['inner']),FLUKA_same_direction_outside_window=I(spatial['inner']),
            GPU_minus_FLUKA_same_direction_window=I(gpu_sec-fl['inner']+spatial['inner'])),
        GPU_global_birth_energy_per_proton=gpu_src,FLUKA_global_birth_energy_per_proton=fl_src,
        FLUKA_missing_direct_by_angle={n:I(fl[n]) for n in OMITTED},CSDA_missing_direct_by_angle={n:I(csda[n]) for n in OMITTED},
        other_proton_by_mother=[dict(process=k[0],parent_FLUKA_pid=k[1],parent_is_beam=k[2]==1,
            dose_MeV_per_proton=I(curves[k][:2].sum(axis=0)),inside_MeV_per_proton=I(curves[k][0]),
            outside_MeV_per_proton=I(curves[k][1]),births_per_proton=float(stats[k][0]),
            born_energy_MeV_per_proton=float(stats[k][1])) for k in sorted_keys],
        metrics={name:dict(plateau=measure(v,MASK),whole=measure(v,prev.X<40),summit=measure(v,(prev.X>=18)&(prev.X<23)),
            peak_bias_pct=float(100*(v.max()/ref.max()-1))) for name,v in candidates.items()},
        scope='FLUKA-labelled births and particle doses used as matched-geometry diagnostics. No empirical scaling. Fixed original GPU primary and accepted-secondary score.')
    write(root/'metrics.json',result)
    labels = dict(AB_depth_cm=prev.X,GPU_fixed_primary=d['GPU_primary_fixed'],FLUKA_total=ref,
        FLUKA_direct_supported_chart=fl['inner'],FLUKA_direct_supported_chart_same_window=fl['inner']-spatial['inner'],
        GPU_secondary=gpu_sec,FLUKA_other_protons=fl['other_protons'],**{f'CSDA_{n}':v for n,v in csda.items()},
        **{f'other_chain_{k[0]}_p{k[1]}_g{k[2]}':curves[k][:2].sum(axis=0) for k in sorted_keys},**candidates)
    np.savetxt(root/'idd_proton_parent_audit.csv',np.column_stack(list(labels.values())),delimiter=',',comments='',header=','.join(labels))
    with PdfPages(root/'bone230_dual_proton_parent_audit.pdf') as pdf:
        fig,axs = plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
        fig.suptitle('Bone230 radial pair | actual archive source aperture +/-1 | fixed primary')
        for label,z,color,ls in (
            ('FLUKA total',ref,'black','-'),('Desktop total',d['desktop_total'],'#a65026','--'),
            ('Prior partial correction',prior,'#767676',':'),('Actual omitted angles + nonprotons',angular,'#2166ac','-'),
            ('Also add FLUKA other-proton score (diagnostic)',with_other,'#14815d','-.')):
            axs[0,0].plot(prev.X,z/z.max(),label=label,ls=ls,color=color,lw=1.1)
            if label!='FLUKA total':
                axs[0,1].plot(prev.X,100*(z/z.max()-ref/ref.max()),label=label,ls=ls,color=color,lw=1.1)
        axs[0,0].set(title='Total IDD: own-peak normalization',ylabel='Dose / own peak')
        axs[0,1].axhline(0,color='black',lw=.6)
        axs[0,1].set(title='Normalized residual, 0 to 18 cm',xlim=(0,18),ylabel='GPU minus FLUKA (pp)')
        for label,z in (('GPU transported secondary',gpu_sec),('FLUKA same angles, whole sphere',fl['inner']),
                        ('FLUKA same angles and transverse window',fl['inner']-spatial['inner'])):
            axs[1,0].plot(prev.X,z,label=label,lw=1.1)
        axs[1,0].set(title='Accepted directions: direct 101 protons',xlim=(0,25),ylabel='MeV cm²/g per incident proton')
        for label,z in (
            ('All other protons',fl['other_protons']),('Neutron parent',sum(v[:2].sum(axis=0) for k,v in curves.items() if k[1]==8)),
            ('Secondary proton, inelastic',curves[(101,1,2)][:2].sum(axis=0)),
            ('Beam proton, elastic recoil',curves[(100,1,1)][:2].sum(axis=0))):
            axs[1,1].plot(prev.X,z,label=label,lw=1.1)
        axs[1,1].set(title='Other protons by immediate parent',xlim=(0,25),ylabel='MeV cm²/g per incident proton')
        for ax in axs.flat:
            ax.set_xlabel('AB depth (cm)'); ax.grid(alpha=.2); ax.legend(fontsize=7)
        pdf.savefig(fig)
        fig.savefig(root/'bone230_dual_proton_parent_audit.png',dpi=170)
        plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=OUT)
    report(cli.parse_args().output.resolve())
