#!/usr/bin/env python3
"""Assemble only direct-101 secondary branches with an unchanged Bone230 primary."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

from audit_bone230_core_implementation import DENSITY, DX, RAW, RESULTS, RUN, csv, digest, dose_components_ab

OUT = RESULTS/'bone230-dual-secondary-score-split'
RAYS = RESULTS/'bone230-dual-fixed-primary-gpu-omitted-source'
TAGS = RESULTS/'bone230-dual-fixed-primary-proton-parent-audit'
X = (np.arange(2000) + .5)*DX
FAC = DENSITY*DX
PLATEAU = X < 18
DESKTOP = Path('/home/xiaojin/桌面/water230_sigma101_T_idd.pdf')


def depth_check(x):
    np.testing.assert_allclose(x, X, atol=1e-9, rtol=0)


def integrate(v, mask=PLATEAU):
    return float(np.sum(v[mask])*FAC)


def read_fluka_scores():
    """FLUKA accepted-direction group; average C and C' per incident proton."""
    tables = []
    for side in ('C', 'Cprime'):
        folder = TAGS/'matched'/side
        status = json.loads((folder/'status.json').read_text())
        assert status['state'] == 'complete' and status['default_scores_identical']
        history = status['histories_per_cycle']
        ncycles = status['cycles']
        cycles = []
        for loop in range(1, ncycles+1):
            g = csv(folder/f'sphere{loop:03d}_GROUP_SCORES.csv')
            # Groups are set by direction AT BIRTH, then carried with the proton.
            # 1 = |u|,|v| <= 1 and E >= 1 MeV; 2 = backward; 3,6 = rejected forward.
            inside = g[g['group'] == 1]
            depth_check(inside['depth_cm'])
            segment = inside['deposit_inside_MeV']-inside['endpoint_inside_MeV']
            assert np.min(segment) >= -1e-10
            omitted = np.zeros((2, len(X)))
            for band, row in ((2,0), (3,1), (6,1)):
                sel = g[g['group'] == band]
                depth_check(sel['depth_cm'])
                omitted[row] += sel['deposit_inside_MeV']+sel['deposit_outside_MeV']
            cycles.append(np.vstack((segment, inside['endpoint_inside_MeV'], inside['deposit_outside_MeV'], *omitted))/(history*FAC))
        tables.append(np.mean(cycles,axis=0))
    return np.mean(tables,axis=0)


def score(v, ref, mask):
    d = 100*(v/v.max()-ref/ref.max())
    return dict(gap_MeV_per_primary=integrate(v-ref,mask), MAE_pp=float(np.mean(abs(d[mask]))),
                RMSE_pp=float(np.sqrt(np.mean(d[mask]**2))), max_abs_pp=float(np.max(abs(d[mask]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    out = parser.parse_args().output
    out.mkdir(parents=True,exist_ok=True)
    desktop_hash = digest(DESKTOP) if DESKTOP.is_file() else None
    manifest = json.loads((RUN/'run_manifest.json').read_text())
    replay = json.loads((RAYS/'status.json').read_text())
    assert replay['state'] == 'complete' and replay['primary_and_forward_scores_verified']
    gpu = csv(RAW)
    rays = csv(RAYS/'idd_gpu_omitted_source.csv')
    ref = csv(TAGS/'idd_proton_parent_audit.csv')
    for table in (gpu,rays,ref): depth_check(table['AB_depth_cm'])
    primary,total,local = (gpu[k] for k in ('GPU_primary_fixed','FLUKA_DOSE','GPU_local101'))
    for p in (ref['GPU_fixed_primary'],rays['GPU_primary_fixed']): np.testing.assert_array_equal(p,primary)
    for t in (ref['FLUKA_total'],rays['FLUKA_Total']): np.testing.assert_array_equal(t,total)
    p0,_,s0,ls,_ = dose_components_ab(manifest)
    np.testing.assert_allclose(p0,primary,atol=1e-7,rtol=0)
    np.testing.assert_allclose(s0+ls,gpu['GPU_transported_secondary'],atol=1e-7,rtol=0)
    back,fw = (rays[k] for k in ('GPU_omitted_backward','GPU_omitted_forward'))
    fl_seg,fl_end,fl_out,fl_back,fl_fw = read_fluka_scores()
    np.testing.assert_allclose(fl_seg+fl_end,ref['FLUKA_direct_supported_chart_same_window'],atol=1e-10,rtol=0)
    np.testing.assert_allclose(fl_seg+fl_end+fl_out,ref['FLUKA_direct_supported_chart'],atol=1e-10,rtol=0)
    np.testing.assert_allclose(fl_back+fl_fw,rays['FLUKA_omitted_direct'],atol=1e-10,rtol=0)
    corrected = primary+local+s0+back+fw
    np.testing.assert_allclose(corrected+ls,rays['gpu_source_only'],atol=1e-7,rtol=0)
    # Keep the original primary curve byte-for-byte in the new CSV. None of
    # the FLUKA sphere scores are used to construct any candidate curve.
    series = dict(desktop_total=gpu['desktop_total'], local_primary_with_old_secondary=rays['fixed_local101'],
                  split_without_omitted=primary+local+s0, with_omitted_keep_Ls=rays['gpu_source_only'],
                  with_omitted_without_Ls=corrected)
    parts = dict(GPU_primary_fixed=primary,GPU_primary_local101=local,GPU_accepted_S0=s0,GPU_old_secondary_Ls=ls,
        GPU_omitted_backward=back,GPU_omitted_forward=fw,FLUKA_accepted_window_segments=fl_seg,
        FLUKA_accepted_window_endpoints=fl_end,FLUKA_accepted_outside_window=fl_out,
        FLUKA_omitted_backward=fl_back,FLUKA_omitted_forward=fl_fw,FLUKA_other_protons=ref['FLUKA_other_protons'])
    masks = dict(plateau_0_18=PLATEAU,whole_0_40=X<40,summit_18_23=(X>=18)&(X<23))
    measures = {key:{region:score(value,total,mask) for region,mask in masks.items()} for key,value in series.items()}
    budgets = {key:integrate(value) for key,value in parts.items()}
    stats = dict(input_sha256={str(path):digest(path) for path in (RAW,RAYS/'idd_gpu_omitted_source.csv',TAGS/'idd_proton_parent_audit.csv')},
        desktop_sha256=desktop_hash,scope='Archived GPU primary and in-chart secondary; backward/rejected-forward from GPU primary + calibrated material birth law with straight-ray CSDA; FLUKA sphere output is reference only. Removing the old Ls is a sensitivity control, not a replacement reaction model.',
        plateau_0_18_MeV_per_primary=budgets, metrics=measures,
        accepted_window_0_18_gap_GPU_S0_minus_FLUKA_segments=integrate(s0-fl_seg),
        accepted_window_0_18_gap_GPU_S0_minus_FLUKA_segments_and_endpoints=integrate(s0-fl_seg-fl_end),
        accepted_full_sphere_0_18_gap_GPU_S0_minus_FLUKA=integrate(s0-fl_seg-fl_end-fl_out),
        regional_accepted_window_segment_gap={key:integrate(s0-fl_seg,(X>=a)&(X<b)) for key,a,b in [('0_5',0,5),('5_10',5,10),('10_18',10,18)]},
        primary_curve_max_diff_to_archive=float(np.max(abs(primary-p0))))
    columns = dict(AB_depth_cm=gpu['AB_depth_cm'],FLUKA_Total=total,**parts,**series)
    tab = out/'idd_secondary_score_split.csv'
    np.savetxt(tab,np.column_stack(tuple(columns.values())),delimiter=',',header=','.join(columns),comments='',fmt='%.17g')
    np.testing.assert_array_equal(csv(tab)['GPU_primary_fixed'],primary)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')

    font_path = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    fontManager.addfont(font_path)
    plt.rcParams.update({'font.family':['DejaVu Sans',FontProperties(fname=font_path).get_name()],
                         'axes.unicode_minus':False,'pdf.fonttype':42})
    fig, ax = plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
    fig.suptitle('Bone230 朝心双束：Secondary 分账与漏角质子对照')
    ax[0,0].plot(X,total/total.max(),'k--',label='FLUKA Total')
    legend = [('桌面 Total','desktop_total','#667085'),('补漏角，保留旧次级移除','with_omitted_keep_Ls','#247ba0'),
              ('补漏角，拆掉旧次级移除（对照）','with_omitted_without_Ls','#c55328')]
    for name,key,color in legend:
        v = series[key]
        ax[0,0].plot(X,v/v.max(),label=name,color=color)
        ax[0,1].plot(X,100*(v/v.max()-total/total.max()),label=name,color=color)
    ax[0,0].set(title='Total：各自峰归 1',xlim=(0,40),ylabel='归一化 IDD')
    ax[0,1].axhline(0,color='k',lw=.7)
    ax[0,1].set(title='平台残差：GPU − FLUKA',xlim=(0,18),ylabel='百分点')
    ax[1,0].plot(X,s0,label='GPU 域内连续 S₀',color='#c55328')
    ax[1,0].plot(X,fl_seg,'k--',label='FLUKA 同窗口沿程计分')
    ax[1,0].plot(X,fl_end,color='#757575',label='FLUKA 同窗口端点计分')
    ax[1,0].set(title='同出生方向、同横向 8×8 cm 窗口',xlim=(0,18),ylabel='IDD (MeV·cm²/g / 入射质子)')
    for label,gpu_v,fl_v,color in [('反向',back,fl_back,'#247ba0'),('域外前向',fw,fl_fw,'#ac4a89')]:
        ax[1,1].plot(X,gpu_v,color=color,label=f'GPU 出生源＋CSDA：{label}')
        ax[1,1].plot(X,fl_v,'--',color=color,label=f'FLUKA 同类轨迹：{label}')
    ax[1,1].set(title='未接收方向：按两支单列',xlim=(0,18),ylabel='IDD (MeV·cm²/g / 入射质子)')
    for plot in ax.flat:
        plot.set_xlabel('AB 深度 (cm)'); plot.grid(alpha=.22); plot.legend(fontsize=8)
    fig.savefig(out/'bone230_secondary_score_split.pdf')
    fig.savefig(out/'bone230_secondary_score_split.png',dpi=160)
    plt.close(fig)
    if desktop_hash is not None: assert digest(DESKTOP) == desktop_hash
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
