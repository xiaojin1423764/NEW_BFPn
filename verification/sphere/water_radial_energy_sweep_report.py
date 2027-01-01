"""Render the Water energy sweep without modifying the original four-case report."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def plot_report(out, results):
    path = out / 'water_radial_dual_source_energy_sweep_IDD.pdf'
    temp = path.with_suffix('.tmp.pdf')
    with PdfPages(temp) as pdf:
        for normalized in (False, True):
            fig, axes = plt.subplots(4, 2, figsize=(12, 13), layout='constrained')
            title = 'Each curve normalized to its own peak' if normalized else 'Absolute dose per incident proton'
            fig.suptitle('Water sphere: C/C′ beams toward the center | AB-depth IDD\n'+title)
            for row, energy in enumerate(sorted(results)):
                case = f'water{energy}'
                a = np.genfromtxt(out/case/f'{case}_radial_dual_idd.csv', delimiter=',', names=True)
                for col, (part, ref) in enumerate((('primary', 'FLUKA_BEAMPART_primary'),
                                                    ('total', 'FLUKA_BEAMPART_primary_plus_matched_chart'))):
                    ax = axes[row,col]
                    g, f = a[f'GPU_{part}'], a[ref]
                    if normalized:
                        g, f = 100*g/g.max(), 100*f/f.max()
                    ax.plot(a['AB_depth_cm'], g, color='#1764aa', label='GPU')
                    ax.plot(a['AB_depth_cm'], f, color='#222222', ls='--', label='FLUKA')
                    bias = results[energy][part]['peak_bias_percent']
                    error = results[energy][part]['regions']['0–18 cm']['mae_pp']
                    subtitle = f'{energy} MeV · {part.capitalize()} | Peak bias {bias:+.2f}%'
                    if normalized:
                        subtitle += f' | 0–18 cm MAE {error:.3f} pp'
                    ax.set(title=subtitle, xlim=(0,40), xlabel='AB depth (cm)',
                           ylabel='Percent of own peak' if normalized else 'MeV/cm per incident proton')
                    ax.grid(alpha=.22)
                    if row == 0:
                        ax.legend(frameon=False)
            pdf.savefig(fig)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(12,7), layout='constrained')
        ax.axis('off')
        ax.set_title('Water: does the peak discrepancy grow with beam energy?')
        rows = []
        for energy in sorted(results):
            for part in ('primary','total'):
                v = results[energy][part]
                r = v['regions']
                error = lambda k: f'{r[k]["mae_pp"]:.3f} / {r[k]["rmse_pp"]:.3f}'
                rows.append([f'{energy}',part.capitalize(),f'{v["peak_bias_percent"]:+.2f}%',
                             f'{v["gpu_peak80_width_cm"]:.3f} / {v["fluka_peak80_width_cm"]:.3f}',
                             error('0–18 cm'),error('0–40 cm'),error('10–75% of FLUKA peak depth')])
        table = ax.table(cellText=rows, colLabels=['MeV','Score','Peak bias','Peak 80% width\nGPU / FLUKA (cm)',
                         '0–18 cm\nMAE / RMSE (pp)','0–40 cm\nMAE / RMSE (pp)',
                         'Relative plateau\nMAE / RMSE (pp)'], cellLoc='center', bbox=[0,.33,1,.57])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (row,_), cell in table.get_celld().items():
            cell.set_edgecolor('#d0d7de')
            if row == 0:
                cell.set_facecolor('#e4eef8')
        notes = ['Relative plateau: between 10% and 75% of the FLUKA peak depth, to avoid averaging different amounts of post-range tail.',
                 'Fixed grid: 2000 × 14 × 14 × 500, 11 × 11 angles. Same stopping table, default straggling, geometry, and score definitions.',
                 '100 MeV repeats the original Water100 tables and reuses its FLUKA reference; 230 MeV reuses the corrected calculation.',
                 '150, 180 and 230 MeV share the same 230 MeV-capable removal and birth tables. Primary is continuous; Total adds matched 101 protons.']
        for i, note in enumerate(notes):
            ax.text(0,.25-.055*i,note,transform=ax.transAxes,fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)
        diagnostic_page(pdf, out, results)
    temp.replace(path)


def diagnostic_page(pdf, out, results):
    beam_file = out / 'beam-depth-control' / 'metrics.json'
    elastic_file = out / 'radial_elastic_event_audit.json'
    if not (beam_file.is_file() and elastic_file.is_file()):
        return
    beam = json.loads(beam_file.read_text())
    elastic = json.loads(elastic_file.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained',
                             gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle('Water: peak bias before AB projection and nuclear-elastic energy loss')
    x = np.arange(2)
    for i, (label, rows) in enumerate((('AB depth', results), ('Beam depth', beam))):
        values = [rows[e if e in rows else str(e)]['primary']['peak_bias_percent'] for e in (180, 230)]
        bars = axes[0, 0].bar(x + (i - .5)*.32, values, width=.32, label=label,
                              color=('#1764aa', '#80abc8')[i])
        axes[0, 0].bar_label(bars, fmt='%0.2f%%', padding=3)
    axes[0, 0].set(xticks=x, xticklabels=['Water 180', 'Water 230'], ylim=(0, 8.8),
                   title='Bias remains in beam-depth scores', ylabel='Primary peak bias (%)')
    axes[0, 0].legend(frameon=False)
    values = [elastic[c]['percent_with_20MeV_loss'] for c in
              ('water100', 'water150', 'water180', 'water230', 'bone230')]
    bars = axes[0, 1].bar(np.arange(5), values, color=['#1764aa']*4 + ['#8269a3'])
    axes[0, 1].bar_label(bars, fmt='%0.2f%%', padding=3)
    axes[0, 1].set(xticks=np.arange(5), xticklabels=['W100', 'W150', 'W180', 'W230', 'B230'],
                   ylim=(0, 3.8), title='Large elastic loss is more common in Water 230',
                   ylabel='FLUKA incident histories (%)')
    for ax in axes[0]:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.axis('off')
    axes[1, 0].text(0, .94,
        'The beam-depth control rotates the same radial FLUKA geometry\n'
        'to score on the beam axis and compares with the original GPU\n'
        'beam-depth IDD. It uses 400,000 FLUKA histories per energy.\n'
        'The residual is already present in the primary continuous score.',
        transform=axes[1, 0].transAxes, va='top', fontsize=10)
    axes[1, 1].text(0, .94,
        'Share of histories with at least one primary ICODE100 event\n'
        'with energy loss ≥20 MeV; 800,000 histories per case.\n'
        'This diagnoses a missing energy-loss tail alongside the low\n'
        'electronic straggling coefficient; it does not apportion the bias.',
        transform=axes[1, 1].transAxes, va='top', fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)
