#!/usr/bin/env python3
"""Separate birth-direction FLUKA scores and test missing-angle CSDA at fixed primary."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np

from fluka_reference import digest, write
from run_bone230_dual_birth_audit import OUT, REF, RESULTS, SIDES
from transport_bone230_reverse import DENSITY, NBINS, RADIUS, STOPPING, read_csv, transport

DESKTOP_DATA = RESULTS/'sigma101-mirror-dual-20261223-source-aware/bone230/gpu/radial/C/radial/idd_source_aware.csv'
LOCAL_DATA = RESULTS/'bone230-radial-primary-local101-dose/bone230/gpu/radial/C/radial/idd_local101.csv'
C_DELTA_OFF = RESULTS/'bone230-radial-secondary-audit/particle-species-delta-off'
GROUPS = dict(other_protons=0, inner=1, backward=2, outside_source=3, cutoff=4, primary=5, clamped=6)
DIRECT = ('inner', 'clamped', 'outside_source', 'backward', 'cutoff')
DROPPED = ('backward', 'outside_source')
EDGES = np.linspace(0,2*RADIUS,NBINS+1)
X = (EDGES[:-1]+EDGES[1:])/2
FAC = DENSITY*float(EDGES[1]-EDGES[0])


def check_depth(depth):
    np.testing.assert_allclose(depth, X, atol=1e-9, rtol=0)


def read_side(root, side, stop, dropped=DROPPED):
    folder = root/'matched'/side
    status = json.loads((folder/'status.json').read_text())
    if status['state']!='complete' or not status['default_scores_identical']:
        raise ValueError(f'Unverified FLUKA replay: {side}')
    arrays = {name:np.zeros(NBINS) for name in GROUPS}
    outside_spatial = {name:np.zeros(NBINS) for name in GROUPS}
    estimate = {name:np.zeros(NBINS) for name in dropped}
    escape = dict.fromkeys(dropped, 0.)
    eff = dict.fromkeys(DIRECT, 0.)
    counts = dict.fromkeys(DIRECT, 0)
    e_y = np.sin(np.deg2rad(10))*(1 if side=='C' else -1)
    e_x = np.cos(np.deg2rad(10))
    for i in range(1,status['cycles']+1):
        prefix = f'sphere{i:03d}'
        b = read_csv(folder/f'{prefix}_BIRTHS.csv')
        g = read_csv(folder/f'{prefix}_GROUP_SCORES.csv')
        assert np.isfinite(g.view(np.float64)).all() and np.isfinite(b.view(np.float64)).all()
        pos = np.column_stack([b[n] for n in ('x','y','z')])
        direction = np.column_stack([b[n] for n in ('dx','dy','dz')])
        if np.unique(np.stack((b['history'], b['track']),axis=-1),axis=0).shape[0] != len(b):
            raise ValueError('Duplicate direct 101 tags')
        ds = direction@[-e_y,0.,e_x]
        max_t = np.maximum(abs(direction@[e_x,0.,e_y]),abs(direction[:,1]))
        energy = b['energy_MeV']
        computed = np.select(((energy < 1)|(energy >= 260), ds<=0, max_t>2*ds, max_t>ds),
                             (4,2,3,6), default=1)
        np.testing.assert_array_equal(computed, b['group'])
        birth_summary = (folder/f'{prefix}_AUDIT_SUMMARY.dat').read_text().splitlines()[0].split()
        np.testing.assert_allclose([b['weight'].sum(), energy@b['weight']],
                                   np.array(birth_summary[1:3],float), rtol=2e-12, atol=1e-9,
                                   err_msg='Direct STUPRF tags must reproduce primary 101 GENSTK totals')
        for name, group in GROUPS.items():
            mask = g['group']==group
            check_depth(g['depth_cm'][mask])
            arrays[name] += g['deposit_inside_MeV'][mask]+g['deposit_outside_MeV'][mask]
            outside_spatial[name] += g['deposit_outside_MeV'][mask]
            if name in DIRECT:
                keep = computed==group
                counts[name] += int(keep.sum())
                eff[name] += energy[keep]@b['weight'][keep]
                if name in dropped:
                    d, eos = transport(pos[keep],direction[keep],energy[keep],b['weight'][keep],
                                       stop['energy_MeV'],stop['stopping_MeV_per_cm'],EDGES,RADIUS)
                    estimate[name] += d
                    escape[name] += eos
    histories = status['histories_per_cycle']*status['cycles']
    for name in dropped:
        np.testing.assert_allclose(estimate[name].sum()+escape[name],eff[name],rtol=2e-12,atol=1e-7)
    def dose(d):
        return {k:v/(histories*FAC) for k,v in d.items()}
    return dose(arrays), dose(estimate), dose(outside_spatial), dict(histories=histories, births=counts,
        birth_MeV_per_incident={n:v/histories for n,v in eff.items()},
        csda_escape_MeV_per_incident={n:v/histories for n,v in escape.items()})


def load_idd(path):
    data = np.loadtxt(path,delimiter=',',skiprows=1)
    check_depth(data[:,0])
    return data[:,1]


def average(left, right):
    return {k:(left[k]+right[k])/2 for k in left}


def integral(z, mask):
    return float(z[mask].sum()*FAC)


def report(root):
    stop = read_csv(STOPPING)
    a,b = [read_side(root,side,stop) for side in SIDES]
    fl, csda, spatial = [average(a[i],b[i]) for i in range(3)]
    delta_off_dir = root/'delta_off/Cprime'
    if json.loads((delta_off_dir/'status.json').read_text())['state']!='complete':
        raise ValueError('Cprime delta-off reference is incomplete')
    delta_on_p = load_idd(REF/'double_all_protons.csv')
    delta_off = {k: (load_idd(C_DELTA_OFF/f'idd_{k}.csv')+load_idd(delta_off_dir/f'idd_{k}.csv'))/2
                 for k in ('all_protons','beam_primary','total')}
    d = read_csv(DESKTOP_DATA)
    local = read_csv(LOCAL_DATA)
    check_depth(d['AB_depth_cm']); check_depth(local['AB_depth_cm'])
    primary, fl_primary, fl_total = [d[k] for k in ('baseline_primary','FLUKA_BEAMPART','FLUKA_DOSE')]
    np.testing.assert_array_equal(fl_total,load_idd(REF/'double_total.csv'))
    np.testing.assert_array_equal(fl_primary,load_idd(REF/'double_beam_primary.csv'))
    np.testing.assert_array_equal(fl_total,local['FLUKA_total'])
    np.testing.assert_allclose(local['primary_continuous'],primary,atol=1e-10,rtol=0)
    sec = d['total_source_aware']-d['primary_energy_accounting']
    np.testing.assert_allclose(local['secondary_transported'],sec,atol=1e-10,rtol=0)
    before = d['total_source_aware']
    fixed = primary+local['local101']+sec
    np.testing.assert_allclose(fixed,local['partial_total'],atol=1e-10,rtol=0)
    nonp_on = fl_total-delta_on_p
    nonp = delta_off['total']-delta_off['all_protons']
    candidates = {'desktop_total':before, 'fixed_primary_local101':fixed,
                  'csda_backward':fixed+csda['backward'],
                  'csda_omitted_angles':fixed+sum(csda.values()),
                  'csda_omitted_angles_plus_nonproton':fixed+sum(csda.values())+nonp,
                  'matched_FLUKA_omitted_angles_plus_nonproton':fixed+sum(fl[n] for n in DROPPED)+nonp}
    platform = X < 18
    all_bins = X < 40
    summit = (X>=18)&(X<23)
    def metric(z, reference, mask):
        raw = z-reference
        norm = 100*(z/z.max()-reference/reference.max())
        return dict(integral_MeV_per_incident=integral(z,mask), signed_integral_gap=integral(raw,mask),
                    mae=float(np.mean(abs(raw[mask]))), rmse=float(np.sqrt(np.mean(raw[mask]**2))),
                    peak_normalized_mae_pp=float(np.mean(abs(norm[mask]))),
                    peak_normalized_rmse_pp=float(np.sqrt(np.mean(norm[mask]**2))),
                    peak_normalized_max_abs_pp=float(np.max(abs(norm[mask]))))
    sums = {k:integral(v,platform) for k,v in fl.items()}
    p_ref = delta_on_p-fl_primary
    resolved = sum(fl[n] for n in DIRECT)+fl['other_protons']
    closure = sum(fl.values())-delta_on_p
    accepted = ('inner', 'clamped')
    accepted_dose = sum(sums[n] for n in accepted)
    accepted_outside_spatial = sum(integral(spatial[n],platform) for n in accepted)
    gpu_dose = integral(sec,platform)
    result = dict(frozen_primary_input_sha256=digest(DESKTOP_DATA), method='Matched FLUKA birth diagnostic, no empirical scale; unchanged archive primary and in-source GPU secondary.',
        pair=dict(zip(SIDES,(a[3],b[3]))),
        plateau_FLUKA_group_dose_MeV_per_incident=sums,
        plateau_FLUKA_group_dose_outside_transverse_window_MeV_per_incident={k:integral(v,platform) for k,v in spatial.items()},
        plateau_GPU_transported_MeV_per_incident=gpu_dose,
        plateau_proton_dose_gap_breakdown_MeV_per_incident=dict(
            accepted_direction_full_FLUKA_minus_GPU=accepted_dose-gpu_dose,
            accepted_direction_FLUKA_outside_transverse_window=accepted_outside_spatial,
            accepted_direction_FLUKA_inside_transverse_window_minus_GPU=accepted_dose-accepted_outside_spatial-gpu_dose,
            missing_directions_direct_FLUKA=sum(sums[n] for n in DROPPED),
            other_FLUKA_protons=sums['other_protons'], below_energy_cutoff_FLUKA=sums['cutoff']),
        plateau_FLUKA_allprotons_minus_BEAMPART=integral(p_ref,platform),
        plateau_track_tally_secondary_vs_USRBIN_MeV_per_incident=integral(resolved-p_ref,platform),
        plateau_track_tally_primary_vs_BEAMPART_MeV_per_incident=integral(fl['primary']-fl_primary,platform),
        plateau_all_proton_track_tally_vs_USRBIN_MeV_per_incident=integral(closure,platform),
        plateau_all_proton_track_tally_vs_USRBIN_raw_rmse=float(np.sqrt(np.mean(closure[platform]**2))),
        plateau_FLUKA_nonproton_delta_on=integral(nonp_on,platform),
        plateau_FLUKA_nonproton_delta_off=integral(nonp,platform),
        plateau_FLUKA_proton_minus_BEAMPART_delta_off=integral(delta_off['all_protons']-delta_off['beam_primary'],platform),
        plateau_proton_residual_after_omitted_tracks_and_local101_vs_delta_off=integral(
            delta_off['all_protons']-(fixed+sum(csda.values())),platform),
        plateau_FLUKA_total_delta_off_minus_on=integral(delta_off['total']-fl_total,platform),
        csda_against_same_fluka_tracks={n:metric(csda[n],fl[n],platform) for n in DROPPED},
        comparison={n:dict(plateau_0_18=metric(v,fl_total,platform), summit_18_23=metric(v,fl_total,summit),
                           whole_0_40=metric(v,fl_total,all_bins), peak_bias_pct=float(100*(v.max()/fl_total.max()-1)))
                    for n,v in candidates.items()})
    # The custom mesh samples continuous track segments, whereas official USRBIN is the reference.
    # Stop before attribution if their integral does not agree to better than 0.5 MeV/p.
    if abs(result['plateau_all_proton_track_tally_vs_USRBIN_MeV_per_incident'])>.5:
        raise ValueError(f'Custom proton scoring does not close: {result}')
    cols = dict(AB_depth_cm=X,GPU_primary_fixed=primary, FLUKA_BEAMPART=fl_primary,FLUKA_DOSE=fl_total,
                GPU_local101=local['local101'],GPU_transported_secondary=sec,
                FLUKA_PROTON_minus_BEAMPART=p_ref,FLUKA_nonproton_delta_on=nonp_on,FLUKA_nonproton_delta_off=nonp,
                **{f'FLUKA_{k}':v for k,v in fl.items()},**{f'CSDA_{k}':v for k,v in csda.items()},**candidates)
    np.savetxt(root/'idd_fixed_primary_dual_audit.csv', np.column_stack(list(cols.values())),
               delimiter=',', comments='', header=','.join(cols))
    write(root/'metrics.json',result)
    with PdfPages(root/'bone230_dual_fixed_primary_total_audit.pdf') as pdf:
        fig,axs = plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
        fig.suptitle('Bone230 sphere | mirrored radial pair | frozen 13 x 13 GPU primary')
        for label,z,color,ls in (
                ('FLUKA',fl_total,'black','-'),
                ('Desktop total',before,'#a65026','--'),
                ('Local 101 only',fixed,'#777777',':'),
                ('Local 101 + omitted-angle CSDA + nonprotons',candidates['csda_omitted_angles_plus_nonproton'],'#1964a3','-')):
            axs[0,0].plot(X,z,label=label,color=color,ls=ls,lw=1.25)
            axs[0,1].plot(X,z/z.max(),label=label,color=color,ls=ls,lw=1.25)
            if label!='FLUKA':
                axs[1,0].plot(X,100*(z/z.max()-fl_total/fl_total.max()),label=label,color=color,ls=ls,lw=1.25)
        axs[0,0].set(title='Absolute total IDD',ylabel='MeV cm²/g per incident proton')
        axs[0,1].set(title='Peak normalized total IDD',ylabel='Dose / own peak')
        axs[1,0].set(title='Peak normalized residual, 0 to 18 cm',xlim=(0,18),ylabel='GPU minus FLUKA (pp)')
        axs[1,0].axhline(0,color='k',lw=.6)
        for n,z in dict(FLUKA_proton_increment=p_ref,GPU_secondary=sec,FLUKA_inner_plus_clamped=fl['inner']+fl['clamped'],
                         FLUKA_omitted_angles=sum(fl[n] for n in DROPPED),FLUKA_other_protons=fl['other_protons']).items():
            axs[1,1].plot(X,z,label=n.replace('_',' '),lw=1)
        axs[1,1].set(title='Proton increment and tagged direct births',xlim=(0,23),ylabel='MeV cm²/g per incident proton')
        for ax in axs.flat:
            ax.grid(alpha=.25); ax.set_xlabel('AB depth (cm)'); ax.legend(fontsize=7)
        pdf.savefig(fig)
        fig.savefig(root/'bone230_dual_fixed_primary_total_audit.png',dpi=170)
        plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=OUT)
    report(cli.parse_args().output.resolve())
