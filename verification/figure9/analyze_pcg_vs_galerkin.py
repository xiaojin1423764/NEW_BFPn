"""Compare full-metric Q1/PCG and sine Galerkin with IDENTICAL FLUKA stopping."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'eq112_113_weak_reference_secondary/pcg_fluka_bone230'
from analyze_water_dst import crossing, normalized


def main():
    reference = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous/bone_230'
    folders = {
        'full_metric_sine_fluka_S': ROOT / 'eq112_113_weak_reference_secondary/full_metric_sine_bone230/angle11/fluka_S',
        'full_metric_Q1_PCG_fluka_S': BASE / 'angle11/fluka_S',
    }
    manifests={name:json.loads((folder/'run_manifest.json').read_text()) for name,folder in folders.items()}
    pcg=manifests['full_metric_Q1_PCG_fluka_S']; sine=manifests['full_metric_sine_fluka_S']
    for key in ('grid','stopping_table_sha256','inputs_sha256','baseline_manifest_sha256'):
        assert pcg[key]==sine[key], key
    pcg_cmd=pcg['command'][1:].copy();sine_cmd=sine['command'][1:].copy()
    for cmd in (pcg_cmd,sine_cmd):cmd[cmd.index('--output-dir')+1]='OUTPUT'
    assert pcg_cmd==sine_cmd, 'Non-angular command parameters differ'
    # Energy, transport, source and all non-angular source files must be identical.
    for name,value in pcg['source_files_sha256'].items():
        if 'angle_diffusion' not in name:
            assert sine['source_files_sha256'][name]==value,name
    curves = {}
    for name, folder in folders.items():
        assert json.loads((folder/'status.json').read_text())['complete']
        d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        assert len(d)==2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
        total=d['primary_material']+d['secondary_material']
        np.testing.assert_allclose(total,np.loadtxt(folder/'idd_total_output.txt')[:,1],atol=1e-10,rtol=0)
        curves[name]={'depth':d['depth_cm'],'primary':normalized(d['primary_continuous']),
                      'total':normalized(total),'raw_min_primary':float(d['primary_continuous'].min()),
                      'raw_min_total':float(total.min())}
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
    fig.suptitle('Bone 230 MeV | Full-metric PCG vs sine Galerkin | Same FLUKA S(E) | 2000/500/11')
    data=[curves['full_metric_sine_fluka_S']['depth']];headers=['depth_cm']
    for col,component in enumerate(('primary','total')):
        ref=np.loadtxt(reference/('idd_primary_output.txt' if component=='primary' else 'idd_secondary_difference.txt'))
        fx,fy=ref[:,0],normalized(ref[:,1 if component=='primary' else 3])
        x=data[0];data.append(np.interp(x,fx,fy));headers.append('fluka_'+component)
        for name,c in curves.items():
            np.testing.assert_array_equal(x,c['depth'])
            y=c[component];delta=100*(y-np.interp(x,fx,fy))
            m=(x>0)&(x<min(6,crossing(fx,fy,.5,distal=False)))&(np.interp(x,fx,fy)>.1)
            row={'variant':name,'component':component,'r80_cm':crossing(x,y,.8),
                 'delta_fluka_r80_mm':10*(crossing(x,y,.8)-crossing(fx,fy,.8)),
                 'max_difference_pp':float(np.max(abs(delta))),
                 'plateau_mae_pp':float(np.mean(abs(delta[m]))),
                 'plateau_rmse_pp':float(np.sqrt(np.mean(delta[m]**2))),
                 'full_0_40_mae_pp':float(np.mean(abs(delta))),
                 'full_0_40_rmse_pp':float(np.sqrt(np.mean(delta**2))),
                 'full_0_25_mae_pp':float(np.mean(abs(delta[x<=25]))),
                 'full_0_25_rmse_pp':float(np.sqrt(np.mean(delta[x<=25]**2))),
                 'raw_min':c['raw_min_'+component]}
            rows.append(row);data.append(y);headers.append(name+'_'+component)
        for r in (0,1):
            ax=axes[r,col];ax.plot(fx,fy,'--',color='black',label='FLUKA',lw=1.6)
            for name,label,color in (
                ('full_metric_Q1_PCG_fluka_S','Full-metric Q1 + PCG + CN, FLUKA S','#d4551b'),
                ('full_metric_sine_fluka_S','Full-metric sine Galerkin, FLUKA S','#007f86')):
                ax.plot(x,curves[name][component],label=label,color=color,lw=1.7)
            ax.set(xlim=(0,40) if r==0 else (19,22),ylim=(-.03,1.08),xlabel='Depth (cm)',
                   ylabel='Peak-normalized IDD',title=(component.title()+' full IDD') if r==0 else 'Bragg peak and distal falloff')
            ax.grid(alpha=.23);ax.spines[['top','right']].set_visible(False)
            if r==0:ax.legend(fontsize=8)
    fig.savefig(BASE/'bone230_pcg_vs_galerkin.pdf')
    fig.savefig(BASE/'bone230_pcg_vs_galerkin.png',dpi=170)
    plt.close(fig)
    np.savetxt(BASE/'normalized_curves.csv',np.column_stack(data),delimiter=',',header=','.join(headers),comments='')
    with (BASE/'comparison_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={'grid':{'nx':2000,'ng':500,'nmu':11,'nom':11,'ny':14,'nz':14},
             'small_angle_approximation':False,'metrics':rows,
             'conventions':['Primary continuous; total primary_material + secondary_material.',
                            'Display negatives clipped and curves peak normalized independently; no depth shifts.',
                            'Full angular q and G retained; finite sine Galerkin truncation and split-step nodal interpolation remain.',
                            'Angular discretization and integration differ: Q1/CN/PCG versus sine Galerkin/exponential.',
                            'Same FLUKA S, grid, non-angular source, input profiles and scoring; verified by manifest hashes.',
                            'A single grid cannot establish convergence or continuum accuracy.']}
    pairwise = []
    x = data[0]
    for component in ('primary','total'):
        a=curves['full_metric_Q1_PCG_fluka_S'][component]
        b=curves['full_metric_sine_fluka_S'][component]
        for end in (25,40):
            mask=x<=end
            delta=100*(a[mask]-b[mask])
            pairwise.append({'component':component,'depth_end_cm':end,
                             'normalized_max_difference_pp':float(np.max(abs(delta))),
                             'normalized_mae_pp':float(np.mean(abs(delta))),
                             'normalized_rmse_pp':float(np.sqrt(np.mean(delta**2)))})
    summary['pairwise_pcg_minus_galerkin']=pairwise
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for row in rows:
        print(json.dumps(row),flush=True)

if __name__=='__main__':main()
