"""Compare centered-FD bone100 IDD with and without FLUKA stopping power."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_sine_galerkin_bone230 import ROOT, normalized, proximal_p50

OUT = ROOT / 'eq112_113_weak_reference_secondary/centered_fd_bone100'
REF = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous/bone_100'

def crossing(x, y, level):
    for i in range(int(np.argmax(y)), len(y)-1):
        if y[i] >= level >= y[i+1] and y[i] != y[i+1]:
            return float(x[i] + (level-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i]))
    raise ValueError('Distal crossing missing')

def main():
    references = {}
    for component, filename, col in (
        ('primary', 'idd_primary_output.txt', 1),
        ('total', 'idd_secondary_difference.txt', 3),
    ):
        a = np.loadtxt(REF / filename)
        references[component] = a[:,0], normalized(a[:,col])
    curves, rows = {}, []
    for variant in ('original_S', 'fluka_S'):
        folder = OUT / 'angle11' / variant
        assert json.loads((folder / 'status.json').read_text())['complete']
        d = np.genfromtxt(folder / 'dose_components_audit.csv', delimiter=',', names=True)
        assert len(d) == 2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
        total = d['primary_material'] + d['secondary_material']
        np.testing.assert_allclose(total, np.loadtxt(folder / 'idd_total_output.txt')[:,1], rtol=0, atol=1e-10)
        curves[variant] = {
            'depth': d['depth_cm'],
            'primary': normalized(d['primary_continuous']),
            'total': normalized(total),
        }
        for component, raw in [('primary', d['primary_continuous']), ('total', total)]:
            x, y = curves[variant]['depth'], curves[variant][component]
            fx, fy = references[component]
            fy_on_x = np.interp(x, fx, fy)
            delta_pp = 100*(y-fy_on_x)
            plateau = (x > 0) & (x < min(6., proximal_p50(fx, fy))) & (fy_on_x > .1)
            whole = (x > 0) & (x <= 10)
            rows.append({
                'grid': '11x11', 'variant': variant, 'component': component,
                'r80_cm': crossing(x,y,.8),
                'delta_fluka_r80_mm': 10*(crossing(x,y,.8)-crossing(fx,fy,.8)),
                'distal_w80_20_mm': 10*(crossing(x,y,.2)-crossing(x,y,.8)),
                'peak_depth_cm': float(x[np.argmax(y)]),
                'plateau_nodes': int(plateau.sum()),
                'plateau_mae_pp': float(np.mean(np.abs(delta_pp[plateau]))),
                'plateau_rmse_pp': float(np.sqrt(np.mean(delta_pp[plateau]**2))),
                'full_0_10_nodes': int(whole.sum()),
                'full_0_10_mae_pp': float(np.mean(np.abs(delta_pp[whole]))),
                'full_0_10_rmse_pp': float(np.sqrt(np.mean(delta_pp[whole]**2))),
                'raw_peak': float(raw.max()), 'raw_min': float(raw.min()),
            })
    np.testing.assert_array_equal(curves['original_S']['depth'], curves['fluka_S']['depth'])
    with (OUT / 'comparison_metrics.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    depths = curves['original_S']['depth']
    columns, headers = [depths], ['depth_cm']
    for component in ('primary','total'):
        fx, fy = references[component]
        columns.append(np.interp(depths,fx,fy))
        headers.append('fluka_'+component+'_normalized')
        for variant in ('original_S','fluka_S'):
            columns.append(curves[variant][component])
            headers.append(variant+'_'+component+'_normalized')
    np.savetxt(OUT/'idd_angle11_normalized.csv',np.column_stack(columns),
               delimiter=',',header=','.join(headers),comments='')
    fig,axes=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
    fig.suptitle('Bone 100 MeV | Full transport | 11 x 11 centered FD + DST-I',fontsize=15)
    for col,component in enumerate(('primary','total')):
        fx,fy=references[component]
        component_rows={r['variant']:r for r in rows if r['component']==component}
        for row in range(2):
            ax=axes[row,col]
            ax.plot(fx,fy,'--',color='#252525',lw=1.7,label='FLUKA reference')
            for variant,label,color in (
                ('original_S','Original S(E)','#d4551b'),
                ('fluka_S','FLUKA S(E)','#007f86'),
            ):
                ax.plot(depths,curves[variant][component],color=color,lw=1.8,label=label)
            ax.set(xlim=(0,10) if row==0 else (3.5,5.7),ylim=(-.02,1.06),
                   xlabel='Depth (cm)',ylabel='Peak-normalized IDD',
                   title=(component.title()+' full IDD') if row==0 else 'Bragg peak and distal falloff')
            ax.grid(alpha=.23)
            ax.spines[['top','right']].set_visible(False)
            ax.legend(fontsize=8)
            if row==0:
                note='Plateau MAE / RMSE (pp)\n'
                note+='\n'.join(f"{label}: {component_rows[key]['plateau_mae_pp']:.3f} / {component_rows[key]['plateau_rmse_pp']:.3f}"
                                for key,label in [('original_S','Original'),('fluka_S','FLUKA S')])
                ax.text(.97,.7,note,transform=ax.transAxes,ha='right',va='top',fontsize=8,color='#465563')
            else:
                note='\n'.join(f"{label} R80 - FLUKA: {component_rows[key]['delta_fluka_r80_mm']:+.3f} mm"
                               for key,label in [('original_S','Original'),('fluka_S','FLUKA S')])
                ax.text(.98,.96,note,transform=ax.transAxes,ha='right',va='top',fontsize=8,color='#465563')
    fig.savefig(OUT/'idd_angle11_fluka_stopping.pdf')
    fig.savefig(OUT/'idd_angle11_fluka_stopping.png',dpi=180)
    plt.close(fig)
    (OUT/'comparison_summary.json').write_text(json.dumps({
        'reference':str(REF),'metrics':rows,
        'conventions':['Only S(E) changes between the centered-FD runs; both primary and secondary use FLUKA S.',
                       'Primary is primary_continuous; total is primary_material plus secondary_material.',
                       'Negative dose clipped to zero; curves independently peak-normalized; no depth shift.',
                       'Plateau is entrance to proximal FLUKA P50; full interval is 0<depth<=10cm.',
                       'FLUKA reference interpolated to solver nodes; equal node weights.']},indent=2))
    for row in rows:
        print(json.dumps(row),flush=True)

if __name__=='__main__':
    main()
