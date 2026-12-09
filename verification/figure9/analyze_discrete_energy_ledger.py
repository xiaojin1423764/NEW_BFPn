"""CN energy closure, split-stage changes and source-transfer accounting."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from run_discrete_energy_ledger import OUT
from run_low_energy_stopping_audit import ROOT, digest
from analyze_water230_peak_refinement import write_csv


def read_case(label,nx):
    folder=OUT/label
    assert json.loads((folder/'status.json').read_text())['complete']
    cn=np.genfromtxt(folder/'cn_energy_ledger.csv',delimiter=',',names=True).reshape(nx,4)
    ta=np.genfromtxt(folder/'transport_angle_ledger.csv',delimiter=',',names=True).reshape(nx,2)
    np.testing.assert_array_equal(cn['secondary'],np.tile([0,1,0,1],(nx,1)))
    np.testing.assert_array_equal(ta['secondary'],np.tile([1,0],(nx,1)))
    # Join independently captured species/stage endpoints, not only final totals.
    for energy_column,stage_column,field in ((0,1,'energy_before'),(1,0,'energy_before')):
        np.testing.assert_allclose(cn['energy_new'][:,energy_column],ta[field][:,stage_column],atol=1e-10,rtol=0)
    for energy_column,stage_column in ((2,1),(3,0)):
        np.testing.assert_allclose(cn['energy_old'][:,energy_column],ta['energy_after_transport2'][:,stage_column],atol=1e-10,rtol=0)
    begin=cn['energy_old'][:,:2].sum(axis=1);end=cn['energy_new'][:,2:].sum(axis=1)
    np.testing.assert_allclose(begin[1:],end[:-1],atol=1e-10,rtol=0)
    dt=cn['dt'];dx=2*dt[:,0]
    removal=np.sum(dt*.5*(cn['removal_old']+cn['removal_new']),axis=1)
    stop=np.sum(dt*.5*(cn['stopping_old']+cn['stopping_new']),axis=1)
    loss=np.sum(dt*.5*(cn['loss_old']+cn['loss_new']),axis=1)
    cut=np.sum(dt*.5*(cn['cutoff_old']+cn['cutoff_new']),axis=1)
    source=np.sum(dt*cn['source_energy'],axis=1)
    t1=ta['energy_after_transport1']-ta['energy_before']
    ang=ta['energy_after_angle']-ta['energy_after_transport1']
    t2=ta['energy_after_transport2']-ta['energy_after_angle']
    transport=(t1+t2).sum(axis=1);angle=ang.sum(axis=1)
    residual=end-begin+removal-source-transport-angle
    np.testing.assert_allclose(residual,0,atol=1e-9,rtol=0)
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    endpoint=(d['primary_material']+d['secondary_material'])*dx
    rows=[]
    for i in range(nx):
        rows.append({'step':i+1,'depth_cm':float((i+1)*dx[i]),'energy_before':float(begin[i]),'energy_after':float(end[i]),
            'cn_material_removal':float(removal[i]),'cn_stopping':float(stop[i]),'cn_catastrophic_removal':float(loss[i]),
            'cn_cutoff_part_of_stopping':float(cut[i]),'cn_T_residual':float(removal[i]-stop[i]-loss[i]),
            'cn_source_injection':float(source[i]),'cn_net_energy_removal':float(removal[i]-source[i]),
            'primary_transport_change':float(t1[i,1]+t2[i,1]),
            'secondary_transport_change':float(t1[i,0]+t2[i,0]),'angle_change':float(angle[i]),
            'closure_residual':float(residual[i]),'endpoint_material_dx':float(endpoint[i])})
    write_csv(folder/'step_ledger.csv',rows)
    centers=(np.arange(nx)+.5)*(40/nx)
    np.savetxt(folder/'cn_step_average_idd.csv',
        np.column_stack((centers,removal/dx,source/dx,(removal-source)/dx,cut/dx)),delimiter=',',
        header='bin_center_cm,material_removal_MeV_per_cm,source_transfer_MeV_per_cm,net_removal_DIAGNOSTIC_MeV_per_cm,cutoff_SUBSET_of_material_MeV_per_cm',comments='')
    summary={'case':label,'nx':nx,'initial_energy':float(begin[0]),'final_energy':float(end[-1]),
        'material_removal':float(sum(removal)),'stopping':float(sum(stop)),'catastrophic_removal':float(sum(loss)),
        'cutoff_already_in_stopping':float(sum(cut)),'T_residual':float(sum(removal-stop-loss)),
        'source_injection':float(sum(source)),'net_energy_removal':float(sum(removal-source)),
        'primary_transport_change':float(np.sum(t1[:,1]+t2[:,1])),
        'secondary_transport_change':float(np.sum(t1[:,0]+t2[:,0])),
        'angle_change':float(sum(angle)),'endpoint_material_rectangle':float(sum(endpoint)),
        'max_cn_residual':float(np.max(abs(cn['cn_residual']))),'max_step_closure_residual':float(max(abs(residual))),
        'global_closure_residual':float(end[-1]-begin[0]+sum(removal-source)-sum(transport)-sum(angle))}
    centers=(np.arange(nx)+.5)*(40/nx)
    window=(centers>=30)&(centers<35)
    summary['cn_material_30_35']=float(sum(removal[window]))
    summary['cn_net_removal_30_35']=float(sum((removal-source)[window]))
    summary['cn_peak_step_average']=float(max(removal/(40/nx)))
    summary['endpoint_rectangle_minus_cn_material']=float(sum(endpoint-removal))
    hashes={str(folder/name):digest(folder/name) for name in ('cn_energy_ledger.csv','transport_angle_ledger.csv','dose_components_audit.csv','run_manifest.json')}
    return rows,summary,hashes


def main():
    cases=[('nx1000',1000),('nx2000',2000)]
    for label,nx in (('fixed_nx1000',1000),('fixed_nx2000',2000)):
        if (OUT/label/'status.json').exists() and json.loads((OUT/label/'status.json').read_text()).get('complete'):cases.append((label,nx))
    summaries=[];data={};hashes={}
    for label,nx in cases:
        rows,summary,hh=read_case(label,nx);summaries.append(summary);data[label]=rows;hashes.update(hh)
    write_csv(OUT/'integrated_ledger.csv',summaries)
    refdir=ROOT.parents[2]/'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230'
    fp=np.loadtxt(refdir/'idd_primary_output.txt')
    fs=np.loadtxt(refdir/'idd_secondary_difference.txt')
    reference=1000*(fp[:,1]+fs[:,1])
    metrics=[];common_metrics=[];common_curves={}
    for label,nx in cases:
        rows=data[label];dx=40/nx;stride=4000//nx
        assert stride*nx==4000
        ref=reference.reshape(nx,stride).mean(axis=1)
        curves={key:np.array([r[key] for r in rows])/dx for key in
                ('endpoint_material_dx','cn_material_removal','cn_net_energy_removal')}
        for name,y in curves.items():
            delta=100*(np.maximum(y,0)/max(y)-np.maximum(ref,0)/max(ref))
            metrics.append({'case':label,'score':name,'integrated_energy':float(sum(y)*dx),
                'peak':float(max(y)),'shape_mae_pp':float(np.mean(abs(delta))),
                'shape_rmse_pp':float(np.sqrt(np.mean(delta**2))),
                'absolute_mae_MeV_per_cm':float(np.mean(abs(y-ref)))})
            if name!='endpoint_material_dx':
                yy=y.reshape(1000,nx//1000).mean(axis=1)
                rr=reference.reshape(1000,4).mean(axis=1)
                ee=100*(np.maximum(yy,0)/max(yy)-rr/max(rr))
                common_metrics.append({'case':label,'score':name,'bin_width_cm':.04,
                    'integrated_energy':float(sum(yy)*.04),'peak':float(max(yy)),
                    'shape_mae_pp':float(np.mean(abs(ee))),'shape_rmse_pp':float(np.sqrt(np.mean(ee**2))),
                    'absolute_mae_MeV_per_cm':float(np.mean(abs(yy-rr)))})
                common_curves[label+'_'+name]=yy
    write_csv(OUT/'score_metrics.csv',metrics)
    write_csv(OUT/'score_metrics_common_0p04.csv',common_metrics)
    np.savetxt(OUT/'curves_common_0p04.csv',np.column_stack(((np.arange(1000)+.5)*.04,
        reference.reshape(1000,4).mean(axis=1),*common_curves.values())),delimiter=',',
        header=','.join(['bin_center_cm','fluka_total',*common_curves]),comments='')
    with PdfPages(OUT/'discrete_energy_ledger.pdf') as pdf:
        for label,nx in cases:
            rows=data[label];x=np.array([r['depth_cm'] for r in rows])
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained');fig.suptitle(f'Water230 {label}: actual CN/Strang stage ledger')
            for key in ('cn_material_removal','cn_source_injection','cn_net_energy_removal'):
                axes[0,0].plot(x,np.cumsum([r[key] for r in rows]),label=key)
            axes[0,0].axhline(230,color='grey',ls=':');axes[0,0].set(title='Cumulative RHS energy (MeV/proton)')
            for key in ('primary_transport_change','secondary_transport_change','angle_change'):
                axes[0,1].plot(x,np.cumsum([r[key] for r in rows]),label=key)
            axes[0,1].set(title='Measured split-stage energy changes (MeV/proton)')
            for key in ('cn_material_removal','cn_source_injection','cn_net_energy_removal'):
                axes[1,0].plot(x,np.array([r[key] for r in rows])/(40/nx),label=key)
            axes[1,0].set(title='CN step-average scores',ylabel='MeV/cm/proton')
            axes[1,1].plot(x,[r['closure_residual'] for r in rows]);axes[1,1].set(title='Step closure residual (MeV/proton)')
            for ax in axes.flat:ax.set(xlabel='Depth (cm)');ax.grid(alpha=.25)
            for ax in axes.flat[:3]:ax.legend(fontsize=7)
            pdf.savefig(fig);fig.savefig(OUT/f'{label}_ledger.png',dpi=150);plt.close(fig)
        for label,nx in cases:
            rows=data[label];dx=40/nx;stride=4000//nx
            centers=(np.arange(nx)+.5)*dx;ref=reference.reshape(nx,stride).mean(axis=1)
            fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
            fig.suptitle(f'{label}: material removal vs modeled net removal; no fitted amplitudes')
            for ax in axes:ax.plot(centers,ref if ax==axes[0] else ref/max(ref),'k--',label='FLUKA total')
            for key in ('endpoint_material_dx','cn_material_removal','cn_net_energy_removal'):
                y=np.array([r[key] for r in rows])/dx
                axes[0].plot(centers,y,label=key);axes[1].plot(centers,np.maximum(y,0)/max(y),label=key)
            for ax in axes:ax.set(xlabel='Depth (cm)',xlim=(0,40));ax.grid(alpha=.25);ax.legend(fontsize=7)
            axes[0].set_ylabel('MeV/cm/proton');axes[1].set_ylabel('Own peak normalized')
            pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        fig.suptitle('Effect of honoring --no-spatial-clipping for secondary')
        any_fixed=False
        for nx in (1000,2000):
            original,fixed=f'nx{nx}',f'fixed_nx{nx}'
            if fixed not in data:continue
            any_fixed=True
            x=(np.arange(nx)+.5)*40/nx
            for ax,key in zip(axes,('cn_material_removal','secondary_transport_change')):
                delta=np.array([b[key]-a[key] for a,b in zip(data[original],data[fixed])])
                if key=='cn_material_removal':delta/=40/nx
                else:delta=np.cumsum(delta)
                ax.plot(x,delta,label=f'Nx={nx}')
        axes[0].set(title='CN material score: fixed minus original',ylabel='MeV/cm/proton')
        axes[1].set(title='Cumulative secondary transport change',ylabel='MeV/proton')
        for ax in axes:ax.set(xlabel='Depth (cm)');ax.grid(alpha=.25);ax.legend()
        if any_fixed:pdf.savefig(fig)
        plt.close(fig)
    notes=[
        'Longitudinal energy current is integral E*J*psi dE dy dz du dv, J=q^-3/2. Stopping volume uses J*sqrt(q)=q^-1. These are different weights for different quantities.',
        'CN endpoint operators are evaluated independently of the block recurrence; removal includes stopping, straggling and full catastrophic loss. Source is the exact array supplied to each secondary CN solve, not the saved last-half-step source proxy.',
        'Both Strang energy half-steps use dt_half*(rate_before+rate_after)/2. No depth trapezoidal approximation is used for the integrated CN ledger.',
        'Cutoff energy is a subset of stopping, verified separately through the moment reconstruction; it must not be added again.',
        'Split transport/angle energy changes are directly measured before/after each stage, not independent surface-flux calculations. The ledger validates energy solves and attributes stage changes; it does not prove physical boundary conservation.',
        'Net removal = material removal - source injection is the modeled two-population energy-removal functional. It is not automatically the FLUKA local dose: unmodeled species, nuclear/recoil energy, escape and tally definitions still require checking.',
        'The original --no-spatial-clipping flag is restricted to primary in the full-memory coupled lambda, despite its global help text. Secondary mean coefficients are still clipped in transport. The streaming pair path uses the flag for both populations.',
        'A corrected isolated source can apply the flag to both populations; locked baseline source and outputs are preserved.']
    notes.append('FLUKA comparison aggregates original 0.01 cm bin averages to each solver step width. CN scores are true step averages; endpoint scores are endpoint values assigned to bins for diagnostic comparison. No normalization or amplitude fit is used for absolute metrics.')
    (OUT/'summary.json').write_text(json.dumps({'complete':True,'cases':summaries,'score_metrics':metrics,
        'common_0p04_metrics':common_metrics,'notes':notes,'input_sha256':hashes},indent=2)+'\n')
    lines=['# Water230 discrete CN/Strang energy ledger','',*notes,'',
        '| Case | Initial | Material removal | Source injection | Net removal | Primary transport change | Secondary transport change | Angle change | Closure residual |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        keys=('initial_energy','material_removal','source_injection','net_energy_removal','primary_transport_change','secondary_transport_change','angle_change','global_closure_residual')
        lines.append('| '+r['case']+' | '+' | '.join(f'{r[k]:.9g}' for k in keys)+' |')
    lines+=['','All integrated energies are MeV per incident proton. Stage changes have their measured sign (positive adds energy).',
        '', '## Consistent depth integration', '',
        '| Case | CN peak (step average) | CN material area 30-35 cm | CN net area 30-35 cm | Endpoint rectangle minus CN material (whole domain) |',
        '|---|---:|---:|---:|---:|']
    for r in summaries:
        keys=('cn_peak_step_average','cn_material_30_35','cn_net_removal_30_35','endpoint_rectangle_minus_cn_material')
        lines.append('| '+r['case']+' | '+' | '.join(f'{r[k]:.9g}' for k in keys)+' |')
    lines += ['', 'The near-invariant CN peak-window area on depth refinement changes the interpretation of the earlier endpoint-curve audit: much of its apparent area growth was diagnostic quadrature/splitting sampling, not an increase in actual integrated CN energy removal. Peak heights still change, so this does not establish convergence to FLUKA.',
        '', 'Artifacts: discrete_energy_ledger.pdf, integrated_ledger.csv, per-case step_ledger.csv and raw stage ledgers.',
        '', 'Reproduce: `verification/figure9/venv/bin/python verification/figure9/run_discrete_energy_ledger.py` and `verification/figure9/venv/bin/python verification/figure9/analyze_discrete_energy_ledger.py`.']
    lookup={r['case']:r for r in summaries}
    lines+=['','## Repair and remaining discrepancy','',
        'The existing --no-spatial-clipping option now reaches both coupled populations in verification/figure9/uv-source/src/bfpm_solver.cu and the maintainable integrated CMake overlay. The isolated fixed_source reproduces the same two-line change on the locked optimized baseline with ledger diagnostics. Default clipping behavior is unchanged when the option is absent.',
        '', '| Nx | Material-removal change after option fix (MeV) | CN peak change (MeV/cm) | Source-injection change (MeV) |',
        '|---|---:|---:|---:|']
    for nx in (1000,2000):
        if f'fixed_nx{nx}' in lookup:
            a,b=lookup[f'nx{nx}'],lookup[f'fixed_nx{nx}']
            lines.append(f"| {nx} | {b['material_removal']-a['material_removal']:.9g} | {b['cn_peak_step_average']-a['cn_peak_step_average']:.9g} | {b['source_injection']-a['source_injection']:.9g} |")
    lines += ['',
        'Use cn_step_average_idd.csv material_removal for a depth-bin representation of the existing equation functional, and preserve source_transfer and net_removal_DIAGNOSTIC separately. Do not relabel net removal as validated FLUKA local deposition or add cutoff again.',
        'The stage ledger identifies a real option bug and a scoring/transfer distinction. It does not identify a validated physical correction that makes the converged curves match FLUKA. Next, derive species-resolved collision deposition/escape from the model tables and align those definitions with FLUKA; do not tune q or normalize away the absolute discrepancy.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))


if __name__=='__main__':main()
