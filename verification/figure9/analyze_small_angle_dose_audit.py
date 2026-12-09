"""Compare full and q=1 score-only Eq.10.8/10.9 on identical water230 psi."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_water_dst import normalized,crossing
from run_small_angle_dose_audit import DEFAULT_OUTPUT
from run_low_energy_stopping_audit import ROOT,digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();out=args.output.resolve();folder=out/'full'
    status=json.loads((folder/'status.json').read_text());assert status['complete']
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    small=np.genfromtxt(folder/'small_angle_dose.csv',delimiter=',',names=True)
    x=d['depth_cm'];assert len(x)==2000
    refroot=ROOT.parents[2]/'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230'
    primary_path=refroot/'idd_primary_output.txt';total_path=refroot/'idd_secondary_difference.txt'
    p=np.loadtxt(primary_path);t=np.loadtxt(total_path)
    definitions={
        'primary_eq108':(d['primary_material'],small['primary_eq108'],p[:,0],normalized(p[:,1]),'Primary: Eq. (10.8), includes catastrophic loss'),
        'secondary_eq109':(d['secondary_material'],small['secondary_eq109'],t[:,0],normalized(t[:,1]),'Secondary: Eq. (10.9)'),
        'total_eq108_109':(d['primary_material']+d['secondary_material'],small['total_eq108_109'],t[:,0],normalized(t[:,3]),'Total: Eq. (10.8) + (10.9)'),
        'primary_continuous':(d['primary_continuous'],small['primary_continuous'],p[:,0],normalized(p[:,1]),'Primary continuous: auxiliary previous-report score'),
    }
    metrics=[];columns=[x];headers=['depth_cm']
    for component,(full,sa,fx,fy,title) in definitions.items():
        ref=np.interp(x,fx,fy);fullnorm=normalized(full)
        for label,raw in (('full_angular',full),('small_angle_score_only',sa)):
            y=normalized(raw);error=100*(y-ref)
            plateau=(x>0)&(x<min(6,crossing(fx,fy,.5,distal=False)))&(ref>.1)
            metrics.append({'component':component,'score':label,'mae_pp':float(np.mean(abs(error))),
                'rmse_pp':float(np.sqrt(np.mean(error**2))),'max_error_pp':float(max(abs(error))),
                'plateau_mae_pp':float(np.mean(abs(error[plateau]))),
                'plateau_rmse_pp':float(np.sqrt(np.mean(error[plateau]**2))),
                'raw_peak':float(max(raw)),'peak_depth_cm':float(x[np.argmax(raw)]),
                'raw_peak_change_percent':float(100*(max(raw)/max(full)-1)),
                'max_normalized_change_from_full_pp':float(100*max(abs(y-fullnorm))),
                'delta_r80_mm':float(10*(crossing(x,y,.8)-crossing(fx,fy,.8)))})
            columns.extend((raw,y));headers.extend((f'{component}_{label}_raw',f'{component}_{label}_normalized'))
        columns.append(ref);headers.append(f'{component}_fluka_normalized')
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=metrics[0].keys());writer.writeheader();writer.writerows(metrics)
    np.savetxt(out/'idd_curves.csv',np.column_stack(columns),delimiter=',',header=','.join(headers),comments='')
    with PdfPages(out/'idd_comparison.pdf') as pdf:
        for index,pair in enumerate((('primary_eq108','total_eq108_109'),('secondary_eq109','primary_continuous'))):
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            fig.suptitle('Water230 PCG | 11x11 angles | same full-metric psi, q=1 only in dose')
            for col,c in enumerate(pair):
                full,sa,fx,fy,title=definitions[c]
                for row in (0,1):
                    ax=axes[row,col]
                    ax.plot(fx,fy,'k--',lw=1.4,label='FLUKA')
                    ax.plot(x,normalized(full),lw=1.6,color='#007f86',label='Full angular dose')
                    ax.plot(x,normalized(sa),lw=1.6,color='#d4551b',label='q=1 dose; same psi')
                    ax.set(title=title if row==0 else 'Bragg peak',xlim=(0,40) if row==0 else (31,34),
                        ylim=(-.02,1.06),xlabel='Depth (cm)',ylabel='Peak-normalized IDD');ax.grid(alpha=.25)
                    if row==0:ax.legend(fontsize=8)
            pdf.savefig(fig)
            if index==0:fig.savefig(out/'idd_comparison.png',dpi=160)
            plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        fig.suptitle('Same psi: change caused only by setting dose geometry factors to one')
        for ax,(c,(full,sa,fx,fy,title)) in zip(axes.flat,definitions.items()):
            ax.plot(x,100*(normalized(sa)-normalized(full)),color='#d4551b')
            ax.set(title=title,xlim=(0,40),xlabel='Depth (cm)',ylabel='Normalized difference (pp)');ax.grid(alpha=.25)
        pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,6.5));ax.axis('off')
        fig.suptitle('Water230 | MAE / RMSE against FLUKA | q=1 only in dose',fontsize=15)
        rows=[]
        for c in definitions:
            a=next(r for r in metrics if r['component']==c and r['score']=='full_angular')
            b=next(r for r in metrics if r['component']==c and r['score']=='small_angle_score_only')
            rows.append([c,f"{a['mae_pp']:.6f}",f"{a['rmse_pp']:.6f}",
                f"{b['mae_pp']:.6f}",f"{b['rmse_pp']:.6f}",f"{b['raw_peak_change_percent']:+.6f}"])
        tab=ax.table(cellText=rows,colLabels=['Component','Full MAE\n(pp)','Full RMSE\n(pp)',
            'q=1 MAE\n(pp)','q=1 RMSE\n(pp)','Raw peak\nchange (%)'],cellLoc='center',
            colWidths=[.27,.145,.145,.145,.145,.15],bbox=[.01,.28,.98,.6])
        tab.auto_set_font_size(False);tab.set_fontsize(9)
        for (row,col),cell in tab.get_celld().items():
            cell.set_edgecolor('#c8ced2')
            if row==0:cell.set_facecolor('#dfe6e9')
        fig.text(.045,.16,'All 2000 depths over 0-40 cm; each curve clipped at zero and normalized to its own peak; no depth shift.',fontsize=9)
        fig.text(.045,.12,'Eq.10.8 primary includes catastrophic loss. The earlier report used primary_continuous instead.',fontsize=9)
        fig.text(.045,.08,'Secondary reference is the FLUKA total-minus-primary difference, not a separate transport-order tally.',fontsize=9)
        pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        fig.suptitle('Raw IDD: no clipping or normalization')
        for ax,c in zip(axes,('primary_eq108','total_eq108_109')):
            full,sa,fx,fy,title=definitions[c]
            ax.plot(x,full,label='Full angular dose');ax.plot(x,sa,label='q=1 dose; same psi')
            ax.set(title=title,xlim=(0,40),xlabel='Depth (cm)',ylabel='Raw IDD');ax.grid(alpha=.25);ax.legend(fontsize=8)
        pdf.savefig(fig);plt.close(fig)
    validation=out/'synthetic_identity.csv';synthetic={}
    if validation.exists():
        data=np.genfromtxt(validation,delimiter=',',names=True)
        synthetic={'max_local_weak_scaled_error':float(max(data['local_weak_scaled_error'])),
                   'max_gpu_stopping_scaled_error':float(max(data['global_scaled_error']))}
        assert max(synthetic.values())<1e-10
    summary={'complete':True,'grid':{'nx':2000,'ny':14,'nz':14,'ng':500,'nmu':11,'nom':11},
        'score_change':'Only explicit q factors in Eq.10.8/10.9 set to 1: sqrt(q)=1, J=q^-3/2=1, hence combined q^-1=1; original psi is retained at every angular node.',
        'psi_unchanged':status['psi_energy_moments_identical'],
        'baseline_dose_column_max_absolute_errors':status['baseline_dose_column_max_absolute_errors'],
        'metrics_convention':'All 2000 depths, 0<x<=40 cm; negatives clipped only for normalization, each curve normalized to its own peak; reference interpolated at solver depths; errors in percentage points.',
        'primary_eq108_convention':'Strict primary includes catastrophic loss; previous report used primary_continuous, which is included separately.',
        'secondary_reference':'FLUKA total minus primary raw difference, independently peak normalized; not a separate transport-order tally.',
        'synthetic_stopping_validation':synthetic,'metrics':metrics,
        'reference_sha256':{str(p):digest(p) for p in (primary_path,total_path)}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Water230: q=1 only in dose, unchanged full-metric psi','',
        'Grid: 2000 depths, dx=0.02 cm, 500 energy groups, 14x14 transverse cells, 11x11 angular nodes.', '',
        'The new diagnostic kernel reads the same in-memory primary/secondary psi as the full score. All energy, angular, spatial and source transport code remains unchanged. The original score kernel remains intact.',
        'Only sqrt(q) in the dose energy operator and q^-3/2 in its angular quadrature are replaced by 1. Their product q^-1 is thus replaced by 1. Angular nodes and angular integration are retained; psi is neither evaluated only at the central node nor rescaled.', '',
        'Full replay matches every original dose-audit column and both saved psi energy moments exactly.', '',
        '## Errors against FLUKA','',
        'MAE/RMSE are in percentage points, all 2000 solver depths over 0-40 cm. Each curve is clipped at zero and independently peak normalized; no depth shift.', '',
        '| Component | Score | MAE (pp) | RMSE (pp) | Raw peak change (%) |',
        '|---|---|---:|---:|---:|']
    lines += [f"| {r['component']} | {r['score']} | {r['mae_pp']:.6f} | {r['rmse_pp']:.6f} | {r['raw_peak_change_percent']:+.6f} |" for r in metrics]
    lines += ['', 'Strict Eq.10.8 primary retains catastrophic loss; primary_continuous is an auxiliary score matching the earlier report convention. Do not compare these two primary definitions as the same quantity.',
        'The secondary FLUKA reference is total minus primary, not a separately identified collision-order tally.', '',
        '## Artifacts','',
        '- idd_comparison.pdf: normalized strict primary/total, secondary/continuous, normalized changes, raw IDD and MAE/RMSE table.',
        '- idd_curves.csv: raw and normalized solver curves plus interpolated references.',
        '- metrics.csv / summary.json: metrics and validation.',
        '- source.patch: isolated diagnostic-only changes.', '',
        '## Reproduce','', '```bash',
        'verification/figure9/venv/bin/python verification/figure9/run_small_angle_dose_audit.py --output /path/to/new/output',
        'verification/figure9/venv/bin/python verification/figure9/analyze_small_angle_dose_audit.py --output /path/to/new/output',
        '```','']
    (out/'README.md').write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
