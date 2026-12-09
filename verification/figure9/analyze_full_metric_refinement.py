"""Compare angle11 and angle21 full-metric runs against FLUKA and each other."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from analyze_full_metric_cases import BASE, CASES, REFERENCE, load, folder
from analyze_water_dst import normalized

OUT=BASE.with_name('full_metric_four_cases_angle21')


def main(cases=CASES, output_base=None):
    OUT = output_base or BASE.with_name('full_metric_four_cases_angle21')
    coarse=json.loads((BASE/'summary.json').read_text())
    fine=json.loads((OUT/'summary.json').read_text())
    index={(r['case'],r['component'],r['method']):r for r in coarse['metrics']}
    changes=[];differences=[]
    for r in fine['metrics']:
        old=index[r['case'],r['component'],r['method']]
        row={'case':r['case'],'component':r['component'],'method':r['method'],
             'depth_end_cm':r['comparison_depth_end_cm']}
        for key in ('full_mae_pp','full_rmse_pp','plateau_mae_pp','plateau_rmse_pp','max_difference_pp','delta_r80_mm'):
            row[key+'_11']=old[key];row[key+'_21']=r[key]
            row[key+'_absolute_error_change']=abs(r[key])-abs(old[key])
            row[key+'_decreased']=abs(r[key])<abs(old[key])
        changes.append(row)
    with PdfPages(OUT/'angle11_vs21_refinement.pdf') as pdf:
        for case in cases:
            material,energy=case[:-3],int(case[-3:])
            fig,axes=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
            fig.suptitle(f'{material.title()} {energy} MeV | Full angular metric + FLUKA S | 11x11 vs 21x21')
            for col,method in enumerate(('pcg','galerkin')):
                c11=load(case,method,11);c21=load(case,method,21)
                a,b=c11['manifest'],c21['manifest']
                for key in ('stopping_table_sha256','inputs_sha256','baseline_manifest_sha256'):
                    assert a[key]==b[key],(case,method,key)
                aa=a['command'][1:].copy();bb=b['command'][1:].copy()
                for cmd in (aa,bb):
                    for flag in ('--nmu','--nom','--output-dir'):cmd[cmd.index(flag)+1]='CHANGED'
                assert aa==bb,(case,method,'non-angle command changed')
                for name, value in c11['source'].items():
                    if method == 'pcg' or 'angle_diffusion' not in name:
                        assert c21['source'][name] == value, (case, method, name)
                # bone230's original Galerkin build fixes dt/rho in its guard;
                # the common build reads those same values from the environment.
                for row,component in enumerate(('primary','total')):
                    ax=axes[row,col]
                    name='idd_primary_output.txt' if component=='primary' else 'idd_secondary_difference.txt'
                    ref=np.loadtxt(REFERENCE/f'{material}_{energy}'/name)
                    fy=normalized(ref[:,1 if component=='primary' else 3])
                    ax.plot(ref[:,0],fy,'--',color='black',lw=1.5,label='FLUKA')
                    for n,c,color in ((11,c11,'#d4551b'),(21,c21,'#007f86')):
                        ax.plot(c['x'],c[component],color=color,lw=1.5,label=f'{n} x {n}')
                    end=25 if case=='bone230' else (10 if energy==100 else 40)
                    mask=c11['x']<=end
                    delta=100*(c21[component]-c11[component])
                    differences.append({'case':case,'method':method,'component':component,'depth_end_cm':end,
                                        'max_normalized_change_pp':float(np.max(abs(delta[mask]))),
                                        'mae_normalized_change_pp':float(np.mean(abs(delta[mask]))),
                                        'rmse_normalized_change_pp':float(np.sqrt(np.mean(delta[mask]**2)))})
                    ax.set(xlim=(0,end),ylim=(-.03,1.08),title=f'{method.upper()} | {component}',
                           xlabel='Depth (cm)',ylabel='Peak-normalized IDD')
                    ax.grid(alpha=.22);ax.legend(fontsize=8)
            pdf.savefig(fig);plt.close(fig)
    for name,data in (('refinement_metrics',changes),('angle11_21_curve_differences',differences)):
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    summary={'changes':changes,'curve_differences':differences,
             'rmse_reduced_count':sum(r['full_rmse_pp_decreased'] for r in changes),'total_curves':len(changes),
             'interpretation':'FLUKA agreement need not improve monotonically with angular refinement. Two grids do not establish convergence order or error to exact PDE.'}
    (OUT/'refinement_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# 11x11 to 21x21 angular refinement','',
           '| Case | Component | Method | RMSE 11 / 21 (pp) | Decreased |','|---|---|---|---:|---|']
    for r in changes:
        lines.append(f"| {r['case']} | {r['component']} | {r['method']} | {r['full_rmse_pp_11']:.3f} / {r['full_rmse_pp_21']:.3f} | {r['full_rmse_pp_decreased']} |")
    lines+=['','All intervals include the Bragg peak: water100/bone100 0-10 cm, water230 0-40 cm, bone230 0-25 cm.',
            summary['interpretation']]
    (OUT/'REFINEMENT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)

if __name__=='__main__':main()
