"""Compare four full-metric PCG/Galerkin cases at matched grid and FLUKA S."""
import csv
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from analyze_water_dst import normalized, crossing
from run_full_metric_case import BASE, ROOT, digest

CASES=('water100','water230','bone100','bone230')
REFERENCE=ROOT.parents[2]/'BFPn_GPU/fluka_inputs/paper_homogeneous'


def folder(case,method,angle=11):
    if angle==21:
        return BASE.with_name('full_metric_four_cases_angle21')/case/method/'fluka_S'
    if case=='bone230':
        parent='pcg_fluka_bone230' if method=='pcg' else 'full_metric_sine_bone230'
        return ROOT/f'eq112_113_weak_reference_secondary/{parent}/angle11/fluka_S'
    return BASE/case/method/'fluka_S'


def load(case,method,angle=11):
    path=folder(case,method,angle)
    status=json.loads((path/'status.json').read_text());assert status['complete']
    manifest=json.loads((path/'run_manifest.json').read_text())
    d=np.genfromtxt(path/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(d)==2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    length=10 if case.endswith('100') else 40
    np.testing.assert_allclose(d['depth_cm'][-1],length,atol=1e-10)
    total=d['primary_material']+d['secondary_material']
    np.testing.assert_allclose(total,np.loadtxt(path/'idd_total_output.txt')[:,1],rtol=0,atol=1e-10)
    source=manifest['source_files_sha256']
    assert digest(Path(manifest['stopping_table']))==manifest['stopping_table_sha256']
    return {'x':d['depth_cm'],'primary_raw':d['primary_continuous'],'total_raw':total,
            'primary':normalized(d['primary_continuous']),'total':normalized(total),
            'manifest':manifest,'status':status,'source':source}


def validate_pair(a,b):
    a,b=a['manifest'],b['manifest']
    for key in ('grid','inputs_sha256','baseline_manifest_sha256','stopping_table_sha256'):
        assert a[key]==b[key],key
    ac=a['command'][1:].copy();bc=b['command'][1:].copy()
    for c in (ac,bc):c[c.index('--output-dir')+1]='OUTPUT'
    assert ac==bc,'Different non-angular command parameters'
    for name,value in a['source_files_sha256'].items():
        if 'angle_diffusion' not in name:assert b['source_files_sha256'][name]==value,name


def main(angle=11, cases=CASES, output_base=None):
    output_base = output_base or (BASE if angle==11 else BASE.with_name('full_metric_four_cases_angle21'))
    output_base.mkdir(parents=True, exist_ok=True)
    rows=[];pairwise=[];outcomes=[];provenance={}
    with PdfPages(output_base/'pcg_vs_galerkin_four_cases.pdf') as pdf:
        for case in cases:
            curves={method:load(case,method,angle) for method in ('pcg','galerkin')}
            validate_pair(curves['pcg'],curves['galerkin'])
            x=curves['pcg']['x'];np.testing.assert_array_equal(x,curves['galerkin']['x'])
            energy=int(case[-3:]);material=case[:-3]
            full_end=25 if case=='bone230' else (10 if energy==100 else 40)
            fig,axes=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
            fig.suptitle(f'{material.title()} {energy} MeV | Full-metric PCG vs sine Galerkin | FLUKA S | 2000/500/{angle}')
            columns=[x];headers=['depth_cm']
            for col,component in enumerate(('primary','total')):
                filename='idd_primary_output.txt' if component=='primary' else 'idd_secondary_difference.txt'
                ref=np.loadtxt(REFERENCE/f'{material}_{energy}'/filename)
                fx,fy=ref[:,0],normalized(ref[:,1 if component=='primary' else 3])
                interpolated=np.interp(x,fx,fy)
                plateau=(x>0)&(x<min(6,crossing(fx,fy,.5,distal=False)))&(interpolated>.1)
                active_interval=x<=full_end
                columns.append(interpolated);headers.append('fluka_'+component)
                stats={}
                for method,c in curves.items():
                    y=c[component];raw=c[component+'_raw'];delta=100*(y-interpolated)
                    imin=int(raw.argmin())
                    item={'case':case,'component':component,'method':method,
                          'r80_cm':crossing(x,y,.8),'delta_r80_mm':10*(crossing(x,y,.8)-crossing(fx,fy,.8)),
                          'max_difference_pp':float(np.max(abs(delta))),
                          'plateau_mae_pp':float(np.mean(abs(delta[plateau]))),
                          'plateau_rmse_pp':float(np.sqrt(np.mean(delta[plateau]**2))),
                          'comparison_depth_end_cm':full_end,
                          'full_mae_pp':float(np.mean(abs(delta[active_interval]))),
                          'full_rmse_pp':float(np.sqrt(np.mean(delta[active_interval]**2))),
                          'whole_domain_mae_pp':float(np.mean(abs(delta))),
                          'whole_domain_rmse_pp':float(np.sqrt(np.mean(delta**2))),
                          'raw_min':float(raw[imin]),'raw_min_depth_cm':float(x[imin]),
                          'raw_min_percent_peak':float(100*raw[imin]/raw.max()),
                          'negative_dose_nodes':int((raw<0).sum()),'seconds':c['status']['seconds']}
                    stats[method]=item;rows.append(item);columns.append(y);headers.append(method+'_'+component)
                delta=100*(curves['pcg'][component]-curves['galerkin'][component])
                pairwise.append({'case':case,'component':component,'depth_end_cm':full_end,
                                 'pcg_minus_galerkin_r80_mm':10*(stats['pcg']['r80_cm']-stats['galerkin']['r80_cm']),
                                 'normalized_max_difference_pp':float(np.max(abs(delta[active_interval]))),
                                 'normalized_mae_pp':float(np.mean(abs(delta[active_interval]))),
                                 'normalized_rmse_pp':float(np.sqrt(np.mean(delta[active_interval]**2)))})
                winners={}
                for key in ('delta_r80_mm','full_mae_pp','full_rmse_pp','plateau_mae_pp','plateau_rmse_pp','max_difference_pp'):
                    p,g=abs(stats['pcg'][key]),abs(stats['galerkin'][key])
                    winners[key]='tie' if np.isclose(p,g,rtol=1e-9,atol=1e-10) else ('pcg' if p<g else 'galerkin')
                outcomes.append({'case':case,'component':component,'better_against_FLUKA':winners})
                for row in (0,1):
                    ax=axes[row,col];ax.plot(fx,fy,'--',color='black',label='FLUKA',lw=1.6)
                    for method,color,label in (('pcg','#d4551b','Q1 + CN + PCG'),('galerkin','#007f86','Sine Galerkin + exponential')):
                        ax.plot(x,curves[method][component],color=color,lw=1.7,label=label)
                    ax.set(xlim=(0,float(x[-1])) if row==0 else (float(fx[np.argmax(fy)])-.9,float(fx[np.argmax(fy)])+.9),
                           ylim=(-.03,1.08),xlabel='Depth (cm)',ylabel='Peak-normalized IDD',
                           title=component.title()+' full IDD' if row==0 else 'Bragg peak and distal falloff')
                    ax.grid(alpha=.23);ax.spines[['top','right']].set_visible(False)
                    if row==0:ax.legend(fontsize=8)
            pdf.savefig(fig);fig.savefig(output_base/f'{case}_pcg_vs_galerkin.pdf');fig.savefig(output_base/f'{case}_pcg_vs_galerkin.png',dpi=170);plt.close(fig)
            np.savetxt(output_base/f'{case}_normalized_curves.csv',np.column_stack(columns),delimiter=',',header=','.join(headers),comments='')
            provenance[case]={m:{'folder':str(folder(case,m,angle)),'manifest_sha256':digest(folder(case,m,angle)/'run_manifest.json'),
                                 'dose_audit_sha256':digest(folder(case,m,angle)/'dose_components_audit.csv')} for m in curves}
    for name,data in (('comparison_metrics',rows),('pairwise_differences',pairwise)):
        with (output_base/f'{name}.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    summary={'grid':{'nx':2000,'ng':500,'nmu':angle,'nom':angle,'ny':14,'nz':14},'metrics':rows,
             'pairwise_differences':pairwise,'outcomes':outcomes,'provenance':provenance,
             'all_pcg_better_full_rmse':all(o['better_against_FLUKA']['full_rmse_pp']=='pcg' for o in outcomes),
             'conventions':['Both methods retain full angular q and G; no small-angle approximation.',
                            'Both primary and secondary use the same material FLUKA S; non-angular sources and commands match.',
                            'Primary is primary_continuous at both energies; total is primary_material + secondary_material.',
                            'Display negatives clipped; each curve peak-normalized; no depth shifts.',
                            'Comparison intervals: 0-10 cm for water100/bone100, 0-40 cm for water230, 0-25 cm for bone230; each includes its Bragg peak. Whole-domain statistics also recorded.',
                            'PCG uses Q1/lumped mass/CN; Galerkin uses full weighted sine mass/exponential.',
                            'Against-FLUKA errors at one grid do not establish PDE discretization accuracy or convergence order.']}
    (output_base/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Full-metric PCG versus sine Galerkin: four cases','',
           f'Both methods use material-specific FLUKA S(E), 2000/500/{angle}, lateral 14x14, and the original full angular operator.',
           'MAE/RMSE use 0-10 cm for water100/bone100, 0-40 cm for water230 and 0-25 cm for bone230; pp means percentage points.','',
           '| Case | Component | R80 error PCG / Galerkin (mm) | RMSE PCG / Galerkin (pp) | Lower RMSE |',
           '|---|---|---:|---:|---|']
    for o in outcomes:
        p=next(r for r in rows if r['case']==o['case'] and r['component']==o['component'] and r['method']=='pcg')
        g=next(r for r in rows if r['case']==o['case'] and r['component']==o['component'] and r['method']=='galerkin')
        lines.append(f"| {o['case']} | {o['component']} | {p['delta_r80_mm']:+.3f} / {g['delta_r80_mm']:+.3f} | {p['full_rmse_pp']:.3f} / {g['full_rmse_pp']:.3f} | {o['better_against_FLUKA']['full_rmse_pp']} |")
    lines+=['','See summary.json outcomes for metric-by-metric winners; a single metric does not determine an overall winner.',
            'Angular spatial discretization and substep integration both differ. These are FLUKA agreement comparisons, not a convergence proof.',
            'Raw negative tails are retained in outputs and reported in comparison_metrics.csv; clipping occurs only for the displayed normalized curves.',
            'The previous 41x41 small-angle job was terminated at user request before these 21x21 runs.' if angle == 21 else 'The previous 41x41 small-angle job was paused during these 11x11 runs.']
    (output_base/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angle',type=int,choices=(11,21),default=11)
    main(parser.parse_args().angle)
