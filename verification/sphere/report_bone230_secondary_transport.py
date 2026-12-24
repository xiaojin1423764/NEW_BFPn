#!/usr/bin/env python3
"""Compare the reverse-proton pass and FLUKA non-proton dose controls separately."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE/'results'
AUDIT = RESULTS/'bone230-radial-secondary-audit'
OUT = AUDIT/'analysis'
REF = RESULTS/'sigma101-mirror-dual-20261217/bone230/fluka/radial/C'
GPU = RESULTS/'bone230-radial-wide-forward-source-chart8/bone230/gpu/radial/C/radial'
DENSITY, DZ = 1.757, .02


def read(folder, name):
    return np.genfromtxt(folder/name, delimiter=',', names=True)


def main():
    x, gpu = np.loadtxt(GPU/'idd_wide_source.csv', delimiter=',', skiprows=1, usecols=(0, 1)).T

    def read_idd(folder, filename, col='MeV_cm2_per_g_per_primary'):
        data = read(folder, filename)
        np.testing.assert_allclose(data['AB_depth_cm'], x, atol=1e-9, rtol=0)
        return data[col]

    on, off = AUDIT/'particle-species', AUDIT/'particle-species-delta-off'
    names = ('ions', 'electrons_positrons', 'neutrons', 'photons', 'deuterons', 'tritons', 'helium3', 'alpha')
    total = read_idd(REF, 'idd_total.csv')
    protons = read_idd(REF, 'idd_all_protons.csv')
    total_off = read_idd(off, 'idd_total.csv')
    protons_off = read_idd(off, 'idd_all_protons.csv')
    spec_on = {name: read_idd(on, f'idd_{name}.csv') for name in names}
    spec_off = {name: read_idd(off, f'idd_{name}.csv') for name in names}
    nonproton = total-protons
    nonproton_off = total_off-protons_off
    for spectra, reference in ((spec_on, nonproton), (spec_off, nonproton_off)):
        partition = sum(spectra[n] for n in names[:4])
        if np.abs((partition-reference)[x<=18].sum()*DENSITY*DZ) > .03:
            raise ValueError('Non-proton components do not reproduce the full minus all-proton score')
    reverse = read_idd(AUDIT/'reverse-csda', 'idd.csv', 'csda_reverse_above_1MeV')
    reverse_ref = read_idd(AUDIT/'reverse-csda', 'idd.csv', 'fluka_direct_reverse_protons')
    birth_local = read_idd(AUDIT/'reverse-csda', 'idd.csv', 'birth_local_comparator')
    keep = x <= 18

    def integral(a, mask=keep):
        return float(a[mask].sum()*DENSITY*DZ)

    def metrics(a, ref):
        d = a-ref
        rel = 100*(a/a.max()-ref/ref.max())
        return dict(integral_0_18_MeV_per_primary=integral(a),
                    deficit_0_18_MeV_per_primary=integral(ref-a),
                    mae_0_18=float(np.abs(d[keep]).mean()),
                    rmse_0_18=float(np.sqrt(np.mean(d[keep]**2))),
                    peak_normalized_mae_0_18_pp=float(np.abs(rel[keep]).mean()),
                    peak_normalized_rmse_0_18_pp=float(np.sqrt(np.mean(rel[keep]**2))),
                    whole_mae=float(np.abs(d).mean()), whole_rmse=float(np.sqrt(np.mean(d**2))),
                    peak_bias_pct=float(100*(a.max()/ref.max()-1)))

    # The delta-off score is a same-geometry Monte Carlo contribution, used as
    # a hybrid control with unrestricted stopping. It is not an independent GPU
    # non-proton production/transport model or a profile fitted to the residual.
    hybrid = gpu + reverse + nonproton_off
    combinations = {'gpu_total_vs_total': metrics(gpu, total),
                    'gpu_plus_reverse_vs_total': metrics(gpu+reverse, total),
                    'gpu_plus_nonproton_delta_off_vs_total': metrics(gpu+nonproton_off, total),
                    'hybrid_vs_total': metrics(hybrid, total),
                    'gpu_vs_all_protons_delta_on': metrics(gpu, protons),
                    'gpu_plus_reverse_vs_all_protons_delta_on': metrics(gpu+reverse, protons),
                    'gpu_vs_all_protons_delta_off': metrics(gpu, protons_off),
                    'gpu_plus_reverse_vs_all_protons_delta_off': metrics(gpu+reverse, protons_off),
                    'fluka_delta_off_total_vs_delta_on_total': metrics(total_off, total)}
    data = dict(AB_depth_cm=x, fluka_total=total, fluka_all_protons=protons,
                fluka_total_delta_off=total_off, fluka_all_protons_delta_off=protons_off,
                fluka_nonprotons=nonproton, fluka_nonprotons_delta_off=nonproton_off,
                gpu_forward=gpu, reverse_csda=reverse, reverse_fluka=reverse_ref,
                hybrid_total=hybrid)
    data.update({f'{n}_delta_on': spec_on[n] for n in names})
    data.update({f'{n}_delta_off': spec_off[n] for n in names})
    np.savetxt(OUT/'bone230_secondary_transport_idd.csv', np.column_stack(list(data.values())),
               delimiter=',', comments='', header=','.join(data))
    out = dict(delta_on={n: integral(v) for n,v in dict(total=total, all_protons=protons,
                   all_nonprotons=nonproton, **spec_on).items()},
               delta_off={n: integral(v) for n,v in dict(total=total_off,all_protons=protons_off,
                   all_nonprotons=nonproton_off,**spec_off).items()},
               comparison=combinations,
               gpu_joint_birth_energy_MeV_per_primary={},
               scope='Case-specific hybrid audit; both added components use FLUKA information from this sphere. No fit/scaling to total IDD.')
    ledger = read(GPU, 'joint_birth_ledger.csv')
    out['gpu_joint_birth_energy_MeV_per_primary'] = {
        n: float(ledger[n]@ledger['dx_cm']) for n in ('all_E','backward_E','outside_chart_E','transported_E')}
    (OUT/'bone230_secondary_transport_metrics.json').write_text(json.dumps(out,indent=2)+'\n')

    plt.rcParams.update({'axes.grid': True, 'grid.alpha': .2, 'font.size': 10})
    with PdfPages(OUT/'bone230_secondary_transport.pdf') as pdf:
        fig, axes = plt.subplots(2, 1, figsize=(11.7,8.3), layout='constrained')
        fig.suptitle('Bone230 radial C sphere: matched backward-proton transport')
        ax = axes[0]
        ax.plot(x, birth_local, color='0.65', lw=.7, label='Deposit at birth (comparison only)')
        ax.plot(x, reverse_ref, 'k', lw=1.1, label='Same FLUKA born-backward tracks')
        ax.plot(x, reverse, color='#1964a3', lw=1., label='Transport along actual negative rays, E ≥ 1 MeV')
        ax.set(xlim=(0,18), ylabel='IDD (MeV cm²/g per primary)',
               title='Matched births: transport versus local scoring and FLUKA')
        ax.legend()
        ax = axes[1]
        for a,label,color in ((protons_off,'FLUKA all protons, hadron δ off','black'),
                              (gpu,'GPU forward baseline','#aaa'),
                              (gpu+reverse,'GPU forward + backward CSDA','#1964a3')):
            ax.plot(x,a,color=color,label=label,lw=1.2)
        ax.set(xlim=(0,18), xlabel='AB depth (cm)', ylabel='IDD (MeV cm²/g per primary)',
               title='Proton-only comparison for unrestricted stopping')
        ax.legend(loc='lower right')
        pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(11.7,8.3), layout='constrained', sharex=True)
        fig.suptitle('Non-proton dose: resolved by FLUKA transport species before scoring')
        colors = ('#c7611c','#1964a3','#40995e','#8959a8')
        for ax,spec,title in ((axes[0],spec_on,'HADROTHE default: discrete hadron δ production on'),
                              (axes[1],spec_off,'Hadron δ production disabled in PBONE')):
            for n,c in zip(names, colors):
                ax.plot(x,spec[n],color=c,label=f'{n.replace("_"," ")}: {integral(spec[n]):.3f} MeV/p (0–18 cm)')
            ax.set(xlim=(0,22), ylim=(0,None), ylabel='IDD (MeV cm²/g per primary)', title=title)
            ax.legend()
        axes[-1].set_xlabel('AB depth (cm)')
        pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(11.7,8.3), layout='constrained')
        fig.suptitle('Bone230 same-geometry hybrid check (not a standalone GPU prediction)')
        lines = [(total,'FLUKA total','black'), (gpu,'GPU forward','0.55'),
                 (gpu+reverse,'GPU + reverse','#1964a3'),
                 (gpu+nonproton_off,'GPU + non-proton (δ off)','#a9582b'),
                 (hybrid,'GPU + both','#1e855c')]
        for a,label,color in lines:
            axes[0].plot(x,a,color=color,label=label,lw=1.3)
            axes[1].plot(x,a-total,color=color,lw=1.3)
        axes[0].set(xlim=(0,28),ylabel='IDD (MeV cm²/g per primary)')
        axes[0].legend(loc='upper left')
        axes[1].set(xlim=(0,18),xlabel='AB depth (cm)',ylabel='IDD difference to FLUKA',
                    title='Entrance/plateau residual on absolute dose scale')
        pdf.savefig(fig); plt.close(fig)
    fig, (ax, residual) = plt.subplots(
        2, 1, figsize=(11.7, 8.3), sharex=True, layout='constrained',
        gridspec_kw={'height_ratios': (2.5, 1)},
    )
    fig.suptitle('Bone230 sphere, radial C incidence: total IDD over 0–40 cm', fontsize=15)
    styles = (
        (total, 'FLUKA total', 'black', '--'),
        (gpu, 'GPU forward baseline', '0.5', '-'),
        (gpu+reverse, 'GPU + backward protons', '#1964a3', '-'),
        (gpu+nonproton_off, 'GPU + non-proton dose (hadron δ off)', '#a9582b', '-'),
        (hybrid, 'GPU + both contributions', '#1e855c', '-'),
    )
    ref_normalized = total / total.max()
    for values, label, color, linestyle in styles:
        normalized = values / values.max()
        ax.plot(x, normalized, label=label, color=color, ls=linestyle,
                lw=1.6 if label.startswith('FLUKA') or values is hybrid else 1.1)
        if values is not total:
            residual.plot(x, 100*(normalized-ref_normalized), color=color, ls=linestyle, lw=1.1)
    ax.set(ylabel='Total IDD / own peak',
           title='Each curve is divided by its own maximum over the full 40 cm')
    ax.legend(loc='upper right')
    residual.axhline(0, color='black', ls='--', lw=.8)
    residual.set(xlim=(0,40), xticks=np.arange(0,41,5), xlabel='AB depth (cm)',
                 ylabel='Difference vs FLUKA\n(percentage points)')
    filename = OUT/'bone230_total_idd_0_40cm_peak_normalized'
    fig.savefig(filename.with_suffix('.pdf'))
    fig.savefig(filename.with_suffix('.png'), dpi=180)
    plt.close(fig)
    print(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
