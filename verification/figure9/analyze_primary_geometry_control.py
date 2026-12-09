"""Compare fixed-physics 8 cm and 80 cm transverse FLUKA apertures."""
import csv
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run_primary_history_attribution import OUT,load_csv
from run_low_energy_stopping_audit import write,digest


def se(a):
    return float(np.std([v.mean() for v in np.array_split(a,40)],ddof=1)/np.sqrt(40))


def main():
    results=[];groups=[];fates=[];stops=[]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for width in [4,40]:
        arrays=[];crossings=[];n=0
        for seed in [1231307,2231307]:
            suffix='' if width==4 else '_wide40'
            folder=OUT/f'n200000_s{seed}{suffix}'
            meta=json.loads((folder/'manifest.json').read_text())
            status=json.loads((folder/'status.json').read_text());assert status['complete']
            for name,sha in status['csv_sha256'].items():assert digest(folder/name)==sha
            h=load_csv(folder/'attribution001_HISTORY.csv')
            c=load_csv(folder/'attribution001_PRIMARY_CROSSINGS.csv')
            _,first=np.unique(np.column_stack((c['history'],c['plane'])),axis=0,return_index=True)
            c=c[np.sort(first)]
            for a in [h,c]:a['history']+=n
            arrays.append(h);crossings.append(c);n+=meta['histories']
        h=np.concatenate(arrays);c=np.concatenate(crossings)
        entry=c[(c['depth_cm']==6)&(c['energy_MeV']>=1)]
        idx=entry['history'].astype(int)-1;terminal=h[idx]
        for depth in [6.,20.,28.,30.,31.,32.,32.4,32.56,32.7,32.9,33.2,34.]:
            b=c[(c['depth_cm']==depth)&(c['energy_MeV']>=1)]
            yes=np.zeros(n,bool);yes[b['history'].astype(int)-1]=True
            absent=~yes[idx];before=terminal['max_z_cm']<depth
            masks={
                'inelastic':absent&before&(terminal['fate']==101),
                'stop_after_elastic':absent&before&(terminal['fate']==12)&(terminal['fate_elastic100']>0),
                'stop_no_elastic':absent&before&(terminal['fate']==12)&(terminal['fate_elastic100']==0),
                'escape':absent&before&np.isin(terminal['fate'],[14,900])}
            accounted=sum(masks.values())
            assert (accounted<=1).all()
            masks['other_subthreshold_or_return']=absent&~accounted.astype(bool)
            row=dict(half_width=width,depth=depth,histories=n,start6_survival=len(entry)/n,
                survival=len(b)/n,survival_se=se(yes.astype(float)))
            for key,mask in masks.items():
                per=np.zeros(n);per[idx]=mask
                row[key]=float(per.mean());row[key+'_se']=se(per)
            if depth>6:
                np.testing.assert_allclose(sum(row[k] for k in masks),len(entry)/n-len(b)/n,atol=1e-14)
            results.append(row)
            if depth in [20.,32.56]:
                for tag,elastic in [('after_elastic',True),('no_elastic',False)]:
                    mask=absent&before&(terminal['fate']==12)&((terminal['fate_elastic100']>0)==elastic)
                    a=terminal[mask];path=a['path_cm']
                    record=dict(half_width=width,target=depth,tag=tag,count=len(a),
                        source_fraction=len(a)/n,median_path=float(np.median(path)) if len(a) else None,
                        path_q10=float(np.quantile(path,.1)) if len(a) else None,
                        path_q90=float(np.quantile(path,.9)) if len(a) else None,
                        fraction_path_lt30=float(np.mean(path<30)) if len(a) else None,
                        source_fraction_path_lt30=float(np.sum(path<30)/n))
                    stops.append(record)
                    if width==40 and depth==32.56 and len(a):
                        sorted_path=np.sort(path)
                        axes[1].plot(sorted_path,np.arange(1,len(a)+1)/len(a),label=tag)
            for tag,mask in [('all',np.ones(len(b),bool)),('no_prior_elastic',b['prior_elastic100']==0),
                             ('prior_elastic',b['prior_elastic100']>0)]:
                a=b[mask];energy=a['energy_MeV'];cos=a['cos_depth']
                groups.append(dict(half_width=width,depth=depth,tag=tag,count=len(a),
                    mean=float(energy.mean()) if len(a) else None,
                    variance=float(energy.var()) if len(a) else None,
                    mean_tan2=float(np.mean(1/cos**2-1)) if len(a) else None))
        for fate in np.unique(h['fate']):
            for tag,mask in [('all',np.ones(n,bool)),('ever_elastic',h['elastic100']>0),('never_elastic',h['elastic100']==0)]:
                a=h[mask&(h['fate']==fate)]
                fates.append(dict(half_width=width,tag=tag,fate=int(fate),fraction=len(a)/n,
                    count=len(a),mean_z=float(a['z_cm'].mean()) if len(a) else None))
    for name,rows in [('geometry_survival_ledger',results),('geometry_conditional_groups',groups),('geometry_fates',fates),('stopping_path_diagnostic',stops)]:
        with (OUT/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    attribution=json.loads((OUT/'summary.json').read_text())
    for width in [4,40]:
        a=[r for r in results if r['half_width']==width]
        axes[0].errorbar([r['depth'] for r in a],[r['survival'] for r in a],
                        yerr=[2*r['survival_se'] for r in a],fmt='o-',label=f'FLUKA width {2*width} cm')
    with (OUT/'solver_states.csv').open() as f:
        sol=list(csv.DictReader(f))
    sol=[r for r in sol if r['case']=='free_T']
    axes[0].plot([float(r['depth']) for r in sol],[float(r['J_mass']) for r in sol],label='PCG free T, no transverse')
    axes[0].set(xlim=(20,34),xlabel='Depth (cm)',ylabel='Per incident',title='Transverse geometry control')
    axes[1].axvline(30,color='grey',ls='--',lw=1)
    axes[1].set(xlim=(5,34),xlabel='Actual curved path to stop (cm)',ylabel='Conditional CDF',
                title='80 cm domain: stopped before 32.56 cm')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/'geometry_and_stopping_paths.pdf')
    fig.savefig(OUT/'geometry_and_stopping_paths.png',dpi=170);plt.close(fig)
    comparisons=[]
    for row in attribution['selected_mass_ledger']:
        if row['start']!=6:continue
        for width in [4,40]:
            g=next(v for v in results if v['half_width']==width and v['depth']==row['target'])
            # Endpoint error = initial mismatch - sigma-loss mismatch - other-loss mismatch.
            start=row['solver_start_mass']-g['start6_survival']
            sigma=g['inelastic']-row['solver_sigma_loss_trapezoid']
            other=g['stop_after_elastic']+g['stop_no_elastic']+g['escape']+g['other_subthreshold_or_return']-row['solver_other_loss']
            gap=row['solver_end_mass']-g['survival']
            np.testing.assert_allclose(start+sigma+other,gap,atol=1e-13)
            comparisons.append(dict(half_width=width,target=g['depth'],solver_end=row['solver_end_mass'],
                fluka_end=g['survival'],gap=gap,initial_mismatch=start,
                measured_sigma_loss=g['inelastic'],solver_sigma_loss=row['solver_sigma_loss_trapezoid'],
                sigma_mismatch_contribution=sigma,measured_other_loss=g['stop_after_elastic']+g['stop_no_elastic']+g['escape']+g['other_subthreshold_or_return'],
                solver_other_loss=row['solver_other_loss'],other_mismatch_contribution=other,
                fluka_stop_after_elastic=g['stop_after_elastic'],fluka_stop_no_elastic=g['stop_no_elastic'],
                fluka_escape=g['escape'],fluka_other_subthreshold=g['other_subthreshold_or_return']))
    write(OUT/'geometry_summary.json',dict(complete=True,histories_per_geometry=400000,
        rows=results,mass_comparisons=comparisons,stopping_paths=stops,
        limits='Physics/beam/longitudinal geometry unchanged; transverse walls moved from +/-4 to +/-40 cm. Same random seeds do not retain paired event histories after paths diverge. Final fates classified before max-z target; other includes E<1 or returning paths. Wide geometry reduces wall escape but does not turn off nuclear elastic interactions.'))
    print(json.dumps(comparisons,indent=2))


if __name__=='__main__':main()
