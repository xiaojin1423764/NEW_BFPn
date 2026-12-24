#!/usr/bin/env python3
"""Close the current Bone230 radial-pair Total residual by scoring channel and depth."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

from audit_bone230_core_implementation import RESULTS, RAW, csv, digest
from report_bone230_secondary_score_split import X, depth_check, integrate

OUT = RESULTS/'bone230-dual-residual-budget'
SPLIT = RESULTS/'bone230-dual-secondary-score-split'/'idd_secondary_score_split.csv'
LATEST = RESULTS/'bone230-dual-secondary-reaction-replacement'/'idd_secondary_reaction_replacement.csv'
TAG = RESULTS/'bone230-dual-fixed-primary-proton-parent-audit'/'idd_proton_parent_audit.csv'
REF = RESULTS/'sigma101-mirror-dual-20261217/bone230/fluka/radial'
DELTA_C = RESULTS/'bone230-radial-secondary-audit/particle-species-delta-off'
DELTA_P = RAW.parent/'delta_off/Cprime'
DESKTOP = Path('/home/xiaojin/桌面/water230_sigma101_T_idd.pdf')
REGIONS = {'0_5':(0.,5.),'5_10':(5.,10.),'10_18':(10.,18.),'0_18':(0.,18.),
           '18_23':(18.,23.),'0_40':(0.,40.)}


def load_idd(path):
    depth, score = np.loadtxt(path,delimiter=',',skiprows=1,usecols=(0,1)).T
    depth_check(depth)
    return score


def stats(gpu, ref, comparison_peak=None):
    pp = 100*(gpu/gpu.max()-ref/ref.max()) if comparison_peak is None else 100*(gpu-ref)/comparison_peak
    return {k:dict(integral_gap_MeV_per_primary=integrate(gpu-ref,(X>=a)&(X<b)),
                   signed_mean_pp=float(np.mean(pp[(X>=a)&(X<b)])),
                   MAE_pp=float(np.mean(abs(pp[(X>=a)&(X<b)]))),
                   RMSE_pp=float(np.sqrt(np.mean(pp[(X>=a)&(X<b)]**2))))
            for k,(a,b) in REGIONS.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=OUT)
    out = ap.parse_args().output
    out.mkdir(parents=True,exist_ok=True)
    desk_sha = digest(DESKTOP) if DESKTOP.is_file() else None
    a,s,b,t = map(csv,(LATEST,SPLIT,RAW,TAG))
    for data in (a,s,b,t): depth_check(data['AB_depth_cm'])
    g,f,p0 = (a[k] for k in ('new_total','FLUKA_Total','GPU_primary_fixed'))
    for score in (s['FLUKA_Total'], b['FLUKA_DOSE'],t['FLUKA_total'],load_idd(REF/'double_total.csv')):
        np.testing.assert_array_equal(score,f)
    np.testing.assert_array_equal(s['GPU_primary_fixed'],p0)
    primary_fl = load_idd(REF/'double_beam_primary.csv')
    np.testing.assert_array_equal(primary_fl,b['FLUKA_BEAMPART'])
    all_protons = load_idd(REF/'double_all_protons.csv')
    np.testing.assert_allclose(all_protons-primary_fl,b['FLUKA_PROTON_minus_BEAMPART'],atol=1e-13,rtol=0)
    local = s['GPU_primary_local101']+a['new']
    in_chart = s['GPU_accepted_S0']
    omitted = s['GPU_omitted_backward']+s['GPU_omitted_forward']
    np.testing.assert_allclose(g,p0+local+in_chart+omitted,atol=1e-12,rtol=0)
    off = {q:(load_idd(DELTA_C/f'idd_{q}.csv')+load_idd(DELTA_P/f'idd_{q}.csv'))/2
           for q in ('total','beam_primary','all_protons')}
    nonp = f-all_protons
    np.testing.assert_allclose(nonp,b['FLUKA_nonproton_delta_on'],atol=1e-13,rtol=0)
    nonp_off = off['total']-off['all_protons']
    np.testing.assert_allclose(nonp_off,b['FLUKA_nonproton_delta_off'],atol=1e-13,rtol=0)
    fl_omitted = s['FLUKA_omitted_backward']+s['FLUKA_omitted_forward']
    fl_other = s['FLUKA_other_protons']
    np.testing.assert_allclose(fl_other,t['FLUKA_other_protons'],atol=1e-13,rtol=0)
    fl_ch = s['FLUKA_accepted_window_segments']+s['FLUKA_accepted_window_endpoints']+s['FLUKA_accepted_outside_window']
    fl_cutoff=b['FLUKA_cutoff']
    tag_close = all_protons-primary_fl-fl_ch-fl_omitted-fl_other-fl_cutoff
    terms = dict(primary=p0-primary_fl, in_window_segments=in_chart-s['FLUKA_accepted_window_segments'],
                 accepted_window_endpoints=-s['FLUKA_accepted_window_endpoints'],
                 accepted_but_outside_spatial_window=-s['FLUKA_accepted_outside_window'],
                 omitted_backward=s['GPU_omitted_backward']-s['FLUKA_omitted_backward'],
                 omitted_forward=s['GPU_omitted_forward']-s['FLUKA_omitted_forward'],
                 other_protons=-fl_other, below_transport_cutoff=-fl_cutoff,
                 local_GPU_minus_FLUKA_nonproton=local-nonp, tag_scoring_difference=-tag_close)
    np.testing.assert_allclose(sum(terms.values()),g-f,atol=3e-14,rtol=0)
    budget={k:{name:integrate(v,(X>=l)&(X<h)) for name,v in terms.items()} for k,(l,h) in REGIONS.items()}
    # Exact signed decomposition of normalizing each curve to its own peak.
    raw=100*(g-f)/g.max()
    penalty=100*f/f.max()*(g.max()-f.max())/g.max()
    norm=100*(g/g.max()-f/f.max())
    np.testing.assert_allclose(norm,raw-penalty,atol=3e-14,rtol=0)
    p, q = np.argmax(g),np.argmax(f)
    peak = dict(gpu_peak_AB_cm=float(X[p]),fluka_peak_AB_cm=float(X[q]),
                gpu_peak_IDD=float(g[p]),fluka_peak_IDD=float(f[q]),
                gpu_minus_fluka_peak_pct=float(100*(g[p]/f[q]-1)),
                gap_at_gpu_peak_IDD=float(g[p]-f[p]),gap_at_fluka_peak_IDD=float(g[q]-f[q]),
                channel_at_gpu_peak_IDD={k:float(v[p]) for k,v in terms.items()},
                channel_at_fluka_peak_IDD={k:float(v[q]) for k,v in terms.items()})
    diag = dict(latest=g, only_replace_secondary_proton_101_reference=g+t['other_chain_101_p1_g2'],
        only_replace_missing_other_protons_reference=g+fl_other,
        only_restore_accepted_outside_window_reference=g+s['FLUKA_accepted_outside_window'],
        only_replace_CSDA_with_tagged_tracks_reference=g+fl_omitted-omitted,
        only_restore_nonproton_delta_off_after_subtracting_local=g+nonp_off-local,
        all_proton_channels_matched_reference=p0+local+(all_protons-primary_fl),
        all_secondary_channels_matched_identity=p0+f-primary_fl)
    steps = dict(desktop=a['desktop_total'], frozen_primary_local_only=b['fixed_primary_local101'],
                 real_aperture_complement_CSDA_with_old_Ls=a['with_old_secondary_Ls'],
                 no_secondary_local_term=a['without_old_Ls'], measured_secondary_local_101=g)
    report=dict(input_sha256={str(k):digest(k) for k in (LATEST,SPLIT,RAW,TAG)},
        scope='Latest corrected Bone230 C/Cprime radial pair, 2000/500/13x13/yz15 with fixed primary. Scores with FLUKA channels substituted are diagnostics only.',
        desktop_sha256=desk_sha, raw_gap_components_MeV_per_primary=budget,
        tagged_proton_check={'integral_0_18_MeV_per_primary':integrate(tag_close),'max_abs_IDD':float(np.max(abs(tag_close)))},
        peak=peak, plateau_normalization=dict(common_FLUKA_peak=stats(g,f,f.max())['0_18'],
            common_GPU_peak=stats(g,f,g.max())['0_18'], independent_peaks=stats(g,f)['0_18'],
            mean_penalty_pp=float(penalty[X<18].mean())),
        ledgers_and_controls={k:integrate(v) for k,v in dict(FL_total_on=f,FL_total_delta_off=off['total'],
            FL_nonproton_on=nonp,FL_nonproton_off=nonp_off,FL_beam_delta_on=primary_fl,FL_beam_delta_off=off['beam_primary'],
            FL_allprotons_delta_on=all_protons,FL_allprotons_delta_off=off['all_protons'],GPU_combined_local=local,
            reference_nonproton_off_minus_GPU_local=nonp_off-local,
            GPU_local_primary=s['GPU_primary_local101'],GPU_local_secondary=a['new'],
            other_from_neutrons=sum(t[n] for n in ('other_chain_101_p8_g2','other_chain_300_p8_g2','other_chain_100_p8_g2')),
            other_from_secondary_proton_101=t['other_chain_101_p1_g2'],other_from_primary_elastic=t['other_chain_100_p1_g1'],
            other_from_secondary_proton_elastic=t['other_chain_100_p1_g2']).items()},
        chronological_controls={k:stats(v,f) for k,v in steps.items()},
        counterfactual_diagnostics={k:{'each_own_peak':stats(v,f),'same_peak':stats(v,f,f.max())} for k,v in diag.items()})
    if desk_sha is not None: assert digest(DESKTOP)==desk_sha
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    columns=dict(AB_depth_cm=a['AB_depth_cm'],GPU_corrected=g,FLUKA_total=f,GPU_primary=p0,FLUKA_primary=primary_fl,
                 common_GPU_peak_error_pp=raw,peak_normalization_penalty_pp=penalty,own_peak_error_pp=norm,**terms)
    np.savetxt(out/'idd_residual_channels.csv',np.column_stack(tuple(columns.values())),delimiter=',',header=','.join(columns),comments='',fmt='%.17g')
    font='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    fontManager.addfont(font)
    plt.rcParams.update({'font.family':['DejaVu Sans',FontProperties(fname=font).get_name()],'pdf.fonttype':42})
    fig, ax=plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
    fig.suptitle('Bone230 朝心双束：当前总剂量误差的逐箱分账')
    for label,v,c in [('次级局部计分替换后',g,'#b9542e'),('桌面 Total',a['desktop_total'],'#727981'),('FLUKA Total',f,'black')]:
        ax[0,0].plot(X,v/v.max(),label=label,color=c,ls='--' if c=='black' else '-')
    ax[0,0].set(xlim=(0,40),title='各自峰归一化',ylabel='IDD / 峰高')
    for label,v,c in [('分别归峰后的差',norm,'#b9542e'),('同用 GPU 峰高的剂量差',raw,'#247fa3'),('仅高峰归一带来的差',-penalty,'#8e719b')]:
        ax[0,1].plot(X,v,label=label,color=c)
    ax[0,1].set(xlim=(0,18),title='把实际剂量差和峰归一化拆开',ylabel='百分点')
    for label,v,c in [('Primary 差值',terms['primary'],'#118468'),('域内沿程差',terms['in_window_segments'],'#247fa3'),
                      ('窗口外质子',terms['accepted_but_outside_spatial_window'],'#8e719b'),('其他质子',terms['other_protons'],'#ad6538'),
                      ('局部计分减 FLUKA 非质子',terms['local_GPU_minus_FLUKA_nonproton'],'#c1484f'),('总差',g-f,'black')]:
        ax[1,0].plot(X,v,label=label,color=c)
    ax[1,0].set(xlim=(0,18),title='平台差值的主要项（GPU − FLUKA）',ylabel='MeV·cm²/g / 入射质子')
    for label,v,c in [('总差',g-f,'black'),('Primary 差值',terms['primary'],'#118468'),('其余计分合计差值',g-f-terms['primary'],'#b9542e')]:
        ax[1,1].plot(X,v,label=label,color=c)
    ax[1,1].set(xlim=(18,23),title='峰区：Primary 与其余项的差值',ylabel='MeV·cm²/g / 入射质子')
    for pane in ax.flat:
        pane.set_xlabel('AB 深度 (cm)'); pane.grid(alpha=.25); pane.legend(fontsize=8)
    fig.savefig(out/'bone230_residual_budget.pdf')
    plt.close(fig)
    print(json.dumps({'raw_gap_0_18':budget['0_18'],'peak':peak,'plateau_normalization':report['plateau_normalization']},indent=2))


if __name__ == '__main__':
    main()
