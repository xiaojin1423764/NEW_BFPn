"""Range-coordinate energy/path budget on measured same-primary histories."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid

from run_primary_joint_history import OUT,ROOT,load_csv
from run_low_energy_stopping_audit import write,digest


def csvout(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    runs=[]
    for folder in sorted(OUT.glob('n*_s*')):
        if (folder/'status.json').exists():
            s=json.loads((folder/'status.json').read_text())
            if s.get('complete'):runs.append((folder,json.loads((folder/'manifest.json').read_text())))
    runs=[(f,m) for f,m in runs if m['histories']==max(v['histories'] for _,v in runs if v['seed']==m['seed'])]
    assert len(runs)>=2
    arrays=[];events=[];counts=[];n=0
    for folder,meta in runs:
        status=json.loads((folder/'status.json').read_text())
        for name,sha in status['csv_sha256'].items():assert digest(folder/name)==sha
        h=load_csv(folder/'joint001_HISTORY.csv');a=load_csv(folder/'joint001_JOINT_EVENTS.csv')
        c=load_csv(folder/'joint001_JOINT_COUNTS.csv')
        assert (h['history']==c['history']).all() and (h['elastic100']==c['elastic100']).all()
        for v in [h,a,c]:v['history']+=n
        arrays.append(h);events.append(a);counts.append(c);n+=len(h)
    h=np.concatenate(arrays);a=np.concatenate(events);c=np.concatenate(counts)
    accepted=(a['match_residual']<1e-6)&(a['second_residual']-a['match_residual']>1e-5)
    assert (a['energy_out'][accepted]<=a['energy_in'][accepted]+1e-8).all()
    e=load_csv(ROOT/'fluka_unrestricted_stopping/water/paper_water_230_stopping001_PWATER_GETLET.csv')
    # Truncated CSDA coordinate R1(E)=int_1^E dE/S(E); below1 is a disclosed residual.
    grid=np.linspace(1,260,100001);s=np.interp(grid,e['energy_MeV'],e['stopping_MeV_per_cm'])
    r=cumulative_trapezoid(1/s,grid,initial=0)
    def R(energy):return np.interp(energy,grid,r,left=0,right=r[-1])
    # Independent exact integral of 1/S for the piecewise-linear input table.
    knots=e['energy_MeV'];sv=e['stopping_MeV_per_cm'];width=np.diff(knots)
    slope=np.diff(sv)/width
    def segment_integral(delta,base,k):
        u=k*delta/base
        factor=np.ones_like(u,dtype=float)
        np.divide(np.log1p(u),u,out=factor,where=np.abs(u)>1e-14)
        return delta/base*factor
    exact=np.r_[0,np.cumsum(segment_integral(width,sv[:-1],slope))]
    def Rex(energy):
        energy=np.clip(np.asarray(energy),knots[0],knots[-1])
        j=np.clip(np.searchsorted(knots,energy,side='right')-1,0,len(knots)-2)
        return exact[j]+segment_integral(energy-knots[j],sv[j],slope[j])
    range_integral_error=float(np.max(abs(Rex(grid)-r)))
    assert range_integral_error<1e-5
    R=Rex
    ai=a[accepted];idx=ai['history'].astype(int)-1
    dE=ai['energy_in']-ai['energy_out'];dR=R(ai['energy_in'])-R(ai['energy_out'])
    energy_loss=np.bincount(idx,weights=dE,minlength=n)
    range_loss=np.bincount(idx,weights=dR,minlength=n)
    ok=np.bincount(idx,minlength=n)
    complete=(ok==c['elastic100'])&(c['unresolved']==0)&(c['pending']==0)
    stops=(h['fate']==12)&complete
    r0=R(c['energy_initial']);rend=R(h['energy_MeV'])
    path=h['path_cm'];depth=h['z_cm']
    projection=path-depth
    continuous_residual=r0-rend-path-range_loss
    deficit=r0-rend-depth
    np.testing.assert_allclose(range_loss+projection+continuous_residual,deficit,atol=2e-13)
    rows=[]
    for label,mask in [
        ('all_stopped',stops),('stopped_no_elastic',stops&(h['elastic100']==0)),
        ('stopped_after_elastic',stops&(h['elastic100']>0)),
        ('stop_before20_after_elastic',stops&(h['max_z_cm']<20)&(h['elastic100']>0)),
        ('stop_before32p56_after_elastic',stops&(h['max_z_cm']<32.56)&(h['elastic100']>0)),
        ('stop_before32p56_no_elastic',stops&(h['max_z_cm']<32.56)&(h['elastic100']==0)),
        ('stop_shortpath30_after_elastic',stops&(h['max_z_cm']<32.56)&(path<30)&(h['elastic100']>0)),
        ('stop_nearnormalpath_after_elastic',stops&(h['max_z_cm']<32.56)&(path>=30)&(h['elastic100']>0))]:
        assert mask.sum()>0
        means={key:float(v[mask].mean()) for key,v in dict(initial_R=r0,end_z=depth,actual_path=path,
            elastic_energy_MeV=energy_loss,elastic_range_cm=range_loss,projection_cm=projection,
            continuous_residual_cm=continuous_residual,total_depth_deficit_cm=deficit).items()}
        uncertainty={}
        for key,value in [('elastic_range_cm',range_loss),('projection_cm',projection),
                          ('continuous_residual_cm',continuous_residual)]:
            # Source-history batches retain rare-event variation; conditional means.
            batch=[]
            for block in np.array_split(np.arange(n),40):
                selected=block[mask[block]]
                if len(selected):batch.append(value[selected].mean())
            uncertainty[key+'_se']=float(np.std(batch,ddof=1)/np.sqrt(len(batch)))
        rows.append(dict(group=label,count=int(mask.sum()),fraction_source=float(mask.mean()),**means,**uncertainty,
            median_elastic_energy_MeV=float(np.median(energy_loss[mask])),
            median_elastic_range_cm=float(np.median(range_loss[mask])),
            median_projection_cm=float(np.median(projection[mask])),
            median_continuous_residual_cm=float(np.median(continuous_residual[mask])),
            fraction_energy_range_gt_projection=float(np.mean(range_loss[mask]>projection[mask]))))
    csvout('range_budget_groups',rows)
    with (OUT/'history_range_budget.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['history','elastic100','fate','complete','initial_energy','z_stop','max_z','path',
            'elastic_loss_MeV','elastic_range_cm','projection_cm','continuous_residual_cm','range_deficit_cm'])
        w.writerows(zip(h['history'].astype(int),h['elastic100'].astype(int),h['fate'].astype(int),complete.astype(int),
            c['energy_initial'],depth,h['max_z_cm'],path,energy_loss,range_loss,projection,continuous_residual,deficit))
    # Event energy transfer and angle can covary; quantify without fitting a transport operator.
    event_rows=[]
    angle=np.degrees(np.arccos(np.clip(ai['cos_scatter'],-1,1)))
    for lo,hi in [(0,1),(1,5),(5,20),(20,50),(50,261)]:
        mask=(dE>=lo)&(dE<hi)
        event_rows.append(dict(loss_lo=lo,loss_hi=hi,count=int(mask.sum()),
            fraction_events=float(mask.mean()),mean_angle=float(angle[mask].mean()),
            mean_range_loss=float(dR[mask].mean()),mean_incoming=float(ai['energy_in'][mask].mean()),
            fraction_total_range_loss=float(dR[mask].sum()/dR.sum()),
            fraction_total_energy_loss=float(dE[mask].sum()/dE.sum())))
    csvout('event_energy_angle',event_rows)
    # Per-seed uncertainty and agreement, without treating shorter prefixes as independent.
    seed_rows=[];offset=0
    for folder,meta in runs:
        here=np.zeros(n,bool);here[offset:offset+meta['histories']]=True;offset+=meta['histories']
        for label,mask in [('stop_before20',stops&(h['max_z_cm']<20)&(h['elastic100']>0)),
                           ('stop_before32p56',stops&(h['max_z_cm']<32.56)&(h['elastic100']>0))]:
            v=here&mask
            seed_rows.append(dict(seed=meta['seed'],group=label,count=int(v.sum()),fraction_source=float(v.sum()/meta['histories']),
                mean_range_loss=float(range_loss[v].mean()),mean_projection=float(projection[v].mean()),
                mean_residual=float(continuous_residual[v].mean())))
    csvout('seed_checks',seed_rows)
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout='constrained')
    selected=rows[3:6]
    xx=np.arange(len(selected));bottom=np.zeros(len(selected))
    for key,label in [('elastic_range_cm','Nuclear elastic energy transfer'),('projection_cm','Actual path minus depth'),
                      ('continuous_residual_cm','Continuous/cutoff residual')]:
        values=np.array([v[key] for v in selected])
        axes[0].bar(xx,values,bottom=bottom,label=label);bottom+=values
    axes[0].set(xticks=xx,xticklabels=['Elastic, stop <20','Elastic, stop <32.56','No elastic, stop <32.56'],
                ylabel='Mean depth shortfall (cm)',title='Measured range-coordinate budget')
    axes[0].tick_params(axis='x',labelrotation=20);axes[0].legend(fontsize=7)
    mask=stops&(h['max_z_cm']<32.56)&(h['elastic100']>0)
    axes[1].hexbin(range_loss[mask],projection[mask],gridsize=55,mincnt=1,bins='log')
    axes[1].set(xlabel='Elastic energy range loss (cm)',ylabel='Actual path minus depth (cm)',title='Elastic histories stopped before peak')
    axes[2].hexbin(dE,angle,gridsize=60,mincnt=1,bins='log')
    axes[2].set(xlabel='Same-primary elastic energy loss (MeV)',ylabel='Same event angular deflection (deg)',title='Energy-angle relation')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(OUT/'joint_range_budget.pdf');fig.savefig(OUT/'joint_range_budget.png',dpi=170);plt.close(fig)
    summary=dict(complete=True,histories=n,elastic_events=int(c['elastic100'].sum()),matched=len(a),accepted=int(accepted.sum()),
        unresolved=int(c['unresolved'].sum()),pending=int(c['pending'].sum()),
        max_matching_residual=float(a['match_residual'].max()),
        complete_history_fraction=float(complete.mean()),truncated_csda_range_230=float(R(230)),
        range_integral_independent_max_error_cm=range_integral_error,
        spin_direction_bounds_verified=bool((np.abs(ai['cos_scatter'])<=1+1e-12).all() and
                                           (np.abs(ai['cos_in'])<=1+1e-12).all() and
                                           (np.abs(ai['cos_out'])<=1+1e-12).all()),
        groups=rows,event_bins=event_rows,seed_checks=seed_rows,
        limits=['Energy/angle use saved GENSTK candidate matched to next original-primary trajectory entrance, not highest outgoing energy.',
            'Energy reconstruction selects candidate identity only. Returned energy/direction are saved event values. Matching ambiguities excluded.',
            'Range coordinate uses unrestricted electronic GETLET from 1 MeV; residual includes energy straggling, below1 path, stopping interpolation, scoring and nonlocal electron conventions.',
            'Budget is a same-history accounting identity, not counterfactual transport with elastic energy or angle switched off.',
            'Projection term includes ALL angular history, not only nuclear elastic deflections. No unique causal percentages for missing PCG primary count inferred.',
            'Stopped complete histories only. Nonelastic-terminated/escaped histories not mislabelled stopped.'])
    write(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
