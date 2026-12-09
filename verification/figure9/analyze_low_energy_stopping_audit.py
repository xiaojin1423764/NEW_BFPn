"""Analyze actual-state low-energy S rescoring and the below-10 MeV control."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_water_dst import normalized, crossing
from run_low_energy_stopping_audit import BASELINE, DEFAULT_OUTPUT, ROOT, digest


def load(folder):
    assert json.loads((folder/'status.json').read_text())['complete']
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    m=np.fromfile(folder/'physical_stopping_moments.bin').reshape(2000,500,4)
    return d,m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=p.parse_args();out=args.output.resolve()
    d,m=load(out/'baseline_capture')
    altered,am=load(out/'fine_S_below10_transport')
    edges=np.linspace(1.,260.,501);h=edges[1]-edges[0]
    s=np.loadtxt(BASELINE/'stopping_faces_audit.csv',delimiter=',',skiprows=1)[:,1]
    M=np.column_stack((h*(s[:-1]+s[1:])/2,h*(s[1:]-s[:-1])/6))
    delta={cap:np.fromfile(out/f'delta_below_{cap:g}MeV.bin').reshape(500,2) for cap in (2,5,10,260)}
    primary=m[:,:,:2];secondary=m[:,:,2:]
    volume=np.einsum('sgk,gk->s',primary,M)
    cutoff=edges[0]*s[0]*(primary[:,0,0]-primary[:,0,1])
    reconstructed=volume+cutoff
    err=float(np.max(abs(reconstructed-d['primary_stopping'])))
    np.testing.assert_allclose(reconstructed,d['primary_stopping'],rtol=1e-10,atol=1e-10)
    altered_stop=np.einsum('sgk,gk->s',am[:,:,:2],M+delta[10])+edges[0]*s[0]*(am[:,0,0]-am[:,0,1])
    altered_error=float(np.max(abs(altered_stop-altered['primary_stopping'])))
    np.testing.assert_allclose(altered_stop,altered['primary_stopping'],rtol=1e-10,atol=1e-10)
    curves={'baseline':{'primary':d['primary_continuous'],'total':d['primary_material']+d['secondary_material']}}
    for cap in delta:
        curves[f'same_psi_fine_S_below{cap}']={
            'primary':curves['baseline']['primary']+np.einsum('sgk,gk->s',primary,delta[cap]),
            'total':curves['baseline']['total']+np.einsum('sgk,gk->s',primary+secondary,delta[cap])}
    curves['fine_S_below10_transport']={'primary':altered['primary_continuous'],
                                        'total':altered['primary_material']+altered['secondary_material']}
    x=d['depth_cm'];metrics=[];references={}
    refroot=ROOT.parents[2]/'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230'
    for component in ('primary','total'):
        path=refroot/('idd_primary_output.txt' if component=='primary' else 'idd_secondary_difference.txt')
        ref=np.loadtxt(path);fx=ref[:,0];fy=normalized(ref[:,1 if component=='primary' else 3])
        references[component]=(fx,fy)
        interpolated=np.interp(x,fx,fy)
        mask=(x>0)&(x<min(6,crossing(fx,fy,.5,distal=False)))&(interpolated>.1)
        baseline=curves['baseline'][component];bn=normalized(baseline)
        for label,values in curves.items():
            raw=values[component];y=normalized(raw);error=100*(y-interpolated)
            metrics.append({'variant':label,'component':component,'raw_peak':float(max(raw)),
                'peak_depth_cm':float(x[np.argmax(raw)]),
                'raw_peak_change_percent':float(100*(max(raw)/max(baseline)-1)),
                'max_raw_change_percent_baseline_peak':float(100*np.max(abs(raw-baseline))/max(baseline)),
                'max_normalized_change_pp':float(100*np.max(abs(y-bn))),
                'mae_pp':float(np.mean(abs(error))),'rmse_pp':float(np.sqrt(np.mean(error**2))),
                'plateau_mae_pp':float(np.mean(abs(error[mask]))),
                'plateau_rmse_pp':float(np.sqrt(np.mean(error[mask]**2))),
                'delta_r80_mm':float(10*(crossing(x,y,.8)-crossing(fx,fy,.8)))})
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=metrics[0].keys());writer.writeheader();writer.writerows(metrics)
    columns=[x];headers=['depth_cm']
    for label,values in curves.items():
        for c,raw in values.items():
            columns.extend((raw,normalized(raw)));headers.extend((f'{label}_{c}_raw',f'{label}_{c}_normalized'))
    columns.extend((volume,cutoff));headers.extend(('primary_stopping_volume','primary_stopping_cutoff'))
    np.savetxt(out/'curves.csv',np.column_stack(columns),delimiter=',',header=','.join(headers),comments='')
    physical=[]
    # Split integrals exactly at the requested energy cap, including a partial cell.
    for cap in (2.,5.,10.):
        a0=np.zeros(500);a1=np.zeros(500)
        for g,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            if lo>=cap:continue
            top=min(cap,hi);xi=2*(top-(lo+hi)/2)/h
            sm=(s[g]+s[g+1])/2;sd=(s[g+1]-s[g])/2
            a0[g]=h/2*(sm*(xi+1)+sd*(xi*xi-1)/2)
            a1[g]=h/2*(sm*(xi*xi-1)/2+sd*(xi**3+1)/3)
        contribution=primary[:,:,0]@a0+primary[:,:,1]@a1
        peak=int(np.argmax(curves['baseline']['primary']))
        physical.append({'energy_cap_MeV':cap,
            'primary_volume_below_cap_at_peak':float(contribution[peak]),
            'primary_cutoff_at_peak':float(cutoff[peak]),
            'primary_continuous_peak':float(curves['baseline']['primary'][peak]),
            'below_cap_volume_percent_continuous_peak':float(100*contribution[peak]/curves['baseline']['primary'][peak]),
            'cutoff_percent_continuous_peak':float(100*cutoff[peak]/curves['baseline']['primary'][peak])})
    selected=('baseline','same_psi_fine_S_below10','same_psi_fine_S_below260','fine_S_below10_transport')
    labels=('Baseline, linear S','Same psi, fine S below 10 MeV','Same psi, fine S all energies','Fine S below 10 MeV in transport')
    with PdfPages(out/'comparison.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        fig.suptitle('Water230 PCG | 11x11 angles | 500 groups | low-energy stopping audit')
        for col,c in enumerate(('primary','total')):
            fx,fy=references[c];axes[0,col].plot(fx,fy,'k--',label='FLUKA')
            for label,title in zip(selected,labels):
                raw=curves[label][c]
                axes[0,col].plot(x,normalized(raw),label=title)
                axes[1,col].plot(x,100*(normalized(raw)-normalized(curves['baseline'][c])),label=title)
            axes[0,col].set(title=f'{c}: peak normalized',xlim=(0,40),ylim=(-.02,1.06),ylabel='Normalized IDD')
            axes[1,col].set(title=f'{c}: change from baseline',xlim=(0,40),ylabel='Difference (pp)')
            for ax in axes[:,col]:ax.set_xlabel('Depth (cm)');ax.grid(alpha=.25)
        axes[0,0].legend(fontsize=7);pdf.savefig(fig);fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for ax,c in zip(axes,('primary','total')):
            for label,title in zip(selected,labels):ax.plot(x,curves[label][c],label=title)
            ax.set(title=f'{c}: raw Bragg peak',xlim=(31,34),xlabel='Depth (cm)',ylabel='Raw IDD');ax.grid(alpha=.25)
        axes[0].legend(fontsize=7);pdf.savefig(fig);plt.close(fig)
    summary={'complete':True,'angular_grid':[11,11],'ng':500,'nx':2000,'dx_cm':.02,
        'baseline_capture_max_stopping_reconstruction_error':err,
        'corrected_transport_max_stopping_reconstruction_error':altered_error,
        'metrics':metrics,'low_energy_primary_contributions':physical,
        'interpretation':'Same-state rescoring isolates coefficient integration in dose. Below-10 transport replaces only the stopping weak volume integral; it is not energy-grid refinement.',
        'limitations':'Fixed P1 energy representation, Emin=1 MeV, T/loss/source and depth errors remain. FLUKA table is the coefficient reference; primary uses continuous score.',
        'reference_sha256':{str(p):digest(p) for p in (refroot/'idd_primary_output.txt',refroot/'idd_secondary_difference.txt')}}
    moment_changes=[]
    for label,old,new in (('primary',m[:,:,:2],am[:,:,:2]),
                          ('secondary',m[:,:,2:],am[:,:,2:])):
        for cap in (10,260):
            use=(edges[:-1]+edges[1:])/2<cap
            for k in range(2):
                denominator=float(np.sum(abs(old[:,use,k])))
                moment_changes.append({'population':label,'coefficient':k+1,
                    'energy_cell_center_below_MeV':cap,
                    'relative_L1_difference_of_physical_moments':float(np.sum(abs(new[:,use,k]-old[:,use,k]))/denominator)})
    summary['transported_physical_moment_changes']=moment_changes
    control=out/'corrected_operator_identity.csv'
    if control.exists():
        identity=np.genfromtxt(control,delimiter=',',names=True)
        assert max(identity['local_weak_scaled_error'])<1e-10
        assert max(identity['global_scaled_error'])<1e-10
        summary['corrected_operator_synthetic_max_local_scaled_error']=float(max(identity['local_weak_scaled_error']))
        summary['corrected_operator_synthetic_max_gpu_scaled_error']=float(max(identity['global_scaled_error']))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Water230: low-energy stopping control, 11x11 angles','',
        'Full 2000-step runs, dx=0.02 cm, 500 groups over [1,260] MeV, 14x14 lateral cells.',
        'The baseline diagnostic replay is checked against the locked PCG baseline in every dose-audit column and both unweighted energy moments.', '',
        '## Method','',
        'Record primary and secondary P1 coefficients integrated with q^-1 dy dz du dv. Reconstruct the stopping score as integral S_h psi_h plus Emin*S(Emin)*psi_h(Emin+) using the numerical outflow trace.',
        'Same-state rescoring uses exact integrals of the original fine stopping table against the same P1 psi; it changes no transported state or boundary flux.',
        'The second full run corrects only the stopping weak volume integral below 10 MeV in both CN transport and dose, with the same energy-face S and numerical flux. All other operators and grids are fixed.', '',
        f'Baseline stopping reconstruction maximum absolute error: {err:.6g}.',
        f'Corrected-transport stopping reconstruction maximum absolute error: {altered_error:.6g}.', '',
        '## Measurements','',
        'Primary is continuous score; total includes primary+secondary material scores. Curves are clipped at zero and independently peak normalized for FLUKA MAE/RMSE; depth interval is 0-40 cm, no shifts.', '',
        '| Variant | Component | Raw peak change (%) | Max normalized change (pp) | FLUKA MAE (pp) | FLUKA RMSE (pp) |',
        '|---|---|---:|---:|---:|---:|']
    lines += [f"| {r['variant']} | {r['component']} | {r['raw_peak_change_percent']:+.6f} | {r['max_normalized_change_pp']:.6f} | {r['mae_pp']:.6f} | {r['rmse_pp']:.6f} |" for r in metrics]
    totals={r['variant']:r for r in metrics if r['component']=='total'}
    b=totals['baseline'];r=totals['same_psi_fine_S_below10'];t=totals['fine_S_below10_transport']
    lines += ['', '## Interpretation', '',
        f"Same-state rescoring changes total FLUKA MAE by {r['mae_pp']-b['mae_pp']:+.6f} pp. Consistently correcting both transport and score changes it by {t['mae_pp']-b['mae_pp']:+.6f} pp; the transported-state response offsets most of the direct rescoring effect.",
        f"The consistent control changes total raw peak by {t['raw_peak_change_percent']:+.6f}% and changes the normalized curve by at most {t['max_normalized_change_pp']:.6f} pp. At 11x11 this does not support the low-energy S volume approximation as a major source of the FLUKA disagreement.", '',
        'This is a low-energy coefficient integration control, not a full energy/depth convergence study. It does not validate the physical source, T or Emin boundary model.', '',
        '## Reproduce','', '```bash',
        'verification/figure9/venv/bin/python verification/figure9/run_low_energy_stopping_audit.py --output /path/to/new/output',
        'verification/figure9/venv/bin/python verification/figure9/analyze_low_energy_stopping_audit.py --output /path/to/new/output',
        '```','']
    (out/'README.md').write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
