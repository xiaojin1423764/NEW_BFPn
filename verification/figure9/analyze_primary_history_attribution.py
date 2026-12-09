"""Separate count, conditional spectrum, angular path and event-history bias.

Diagnostic algebra and conditional associations only: no fitted transport or
counterfactual claim that deleting elastic events leaves other paths fixed.
"""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_primary_history_attribution import OUT, ROOT, PLANES, load_csv
from run_low_energy_stopping_audit import write,digest

EDGES=np.linspace(1,260,501)
E=(EDGES[:-1]+EDGES[1:])/2
H=EDGES[1]-EDGES[0]


def csvout(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def per_history(values,ids,n):
    return np.bincount(ids.astype(int)-1,weights=values,minlength=n)


def batch_se(values):
    batches=np.array_split(values,40)
    return float(np.std([np.mean(v) for v in batches],ddof=1)/np.sqrt(len(batches)))


def main():
    folders=[]
    for f in sorted(OUT.glob('n*_s*')):
        if not (f/'status.json').exists():continue
        status=json.loads((f/'status.json').read_text())
        if status.get('complete'):
            meta=json.loads((f/'manifest.json').read_text())
            if meta.get('lateral_half_width_cm',4)==4:folders.append((f,meta))
    # Exclude shorter prefixes of the same random stream.
    folders=[(f,m) for f,m in folders if m['histories']==max(v['histories'] for _,v in folders if v['seed']==m['seed'])]
    assert len(folders)>=2
    histories=[];crossings=[];deposits=[];offset=0;repeats=0
    for folder,meta in folders:
        status=json.loads((folder/'status.json').read_text())
        for name,sha in status['csv_sha256'].items():assert digest(folder/name)==sha
        h=load_csv(folder/'attribution001_HISTORY.csv')
        c=load_csv(folder/'attribution001_PRIMARY_CROSSINGS.csv')
        d=load_csv(folder/'attribution001_TAGGED_DEPOSIT.csv')
        assert len(h)==meta['histories'] and (h['history']==np.arange(1,len(h)+1)).all()
        _,first=np.unique(np.column_stack((c['history'],c['plane'])),axis=0,return_index=True)
        repeats+=len(c)-len(first);c=c[np.sort(first)]
        assert (c['prior_inelastic101']==0).all() and (c['weight']==1).all()
        assert (c['prior_elastic100']<=h['elastic100'][c['history'].astype(int)-1]).all()
        for a in [h,c,d]:a['history']+=offset
        histories.append(h);crossings.append(c);deposits.append(d);offset+=len(h)
    h=np.concatenate(histories);c=np.concatenate(crossings);d=np.concatenate(deposits);n=len(h)
    table=load_csv(ROOT/'fluka_unrestricted_stopping/water/paper_water_230_stopping001_PWATER_GETLET.csv')
    def stopping(energy):return np.interp(energy,table['energy_MeV'],table['stopping_MeV_per_cm'])
    group_rows=[];counts=[];spectra=[];cohorts=[];fates=[];dose_rows=[];decompositions=[];solver_rows=[]
    hist_by_depth={}
    for depth in PLANES:
        b=c[(abs(c['depth_cm']-depth)<1e-7)&(c['energy_MeV']>=1)]
        ids=b['history'].astype(int)-1;hist_by_depth[depth]=b
        score=stopping(b['energy_MeV'])/b['cos_depth']
        survival=len(b)/n;proxy=score.sum()/n
        count_per=per_history(np.ones(len(b)),b['history'],n)
        score_per=per_history(score,b['history'],n)
        counts.append(dict(depth=depth,survival=survival,survival_se=batch_se(count_per),
            stopping_proxy=proxy,stopping_proxy_se=batch_se(score_per),
            fraction_cos_lt_inv_sqrt2=float(np.mean(b['cos_depth']<1/np.sqrt(2))),
            fraction_cos_lt_inv_sqrt3=float(np.mean(b['cos_depth']<1/np.sqrt(3)))))
        # Complete disjoint mixture of current crossing histories.
        for label,mask in [('all',np.ones(len(b),bool)),('no_prior_elastic',b['prior_elastic100']==0),
                           ('prior_elastic',b['prior_elastic100']>0)]:
            a=b[mask];energy=a['energy_MeV'];cos=a['cos_depth']
            assert len(a)>0
            bulk=stopping(energy)/cos
            row=dict(depth=depth,tag=label,count=len(a),survival=len(a)/n,
                fraction_crossings=len(a)/len(b),mean=float(energy.mean()),variance=float(energy.var()),
                q01=float(np.quantile(energy,.01)),q16=float(np.quantile(energy,.16)),
                median=float(np.median(energy)),q84=float(np.quantile(energy,.84)),
                mean_tan2=float(np.mean(1/cos**2-1)),mean_pathfactor=float(np.mean(1/cos)),
                stopping_proxy=float(bulk.sum()/n),conditional_score=float(bulk.mean()),
                low_tail_fraction=float(np.mean(energy<np.median(b['energy_MeV'])-10)))
            group_rows.append(row)
            hist,_=np.histogram(energy,bins=EDGES)
            for j in range(500):spectra.append(dict(origin='FLUKA',depth=depth,tag=label,energy=E[j],density=hist[j]/n/H))
        clean=next(r for r in group_rows if r['depth']==depth and r['tag']=='no_prior_elastic')
        elastic=next(r for r in group_rows if r['depth']==depth and r['tag']=='prior_elastic')
        allrow=group_rows[-3];p=elastic['fraction_crossings']
        within=(1-p)*clean['variance']+p*elastic['variance']
        between=p*(1-p)*(elastic['mean']-clean['mean'])**2
        np.testing.assert_allclose(within+between,allrow['variance'],rtol=1e-12,atol=1e-9)
        counts[-1].update(elastic_fraction=p,variance_within=within,variance_between=between,
                         tail_elastic_fraction=float(np.mean(b['prior_elastic100'][b['energy_MeV']<np.median(b['energy_MeV'])-10]>0))
                         if np.any(b['energy_MeV']<np.median(b['energy_MeV'])-10) else 0.)
    # Primary terminal state: distinguish stop, nonelastic termination, escape.
    for label,mask in [('all',np.ones(n,bool)),('ever_elastic',h['elastic100']>0),('never_elastic',h['elastic100']==0)]:
        for code in np.unique(h['fate']):
            a=h[mask&(h['fate']==code)]
            fates.append(dict(tag=label,fate=int(code),count=len(a),fraction_source=len(a)/n,
                conditional_fraction=len(a)/np.count_nonzero(mask),
                mean_z=float(a['z_cm'].mean()) if len(a) else None,
                mean_path=float(a['path_cm'].mean()) if len(a) else None))
    # Follow cohorts at an actual entry plane, including all later losses.
    for start in [6.,20.,28.,30.]:
        a=hist_by_depth[start]
        for target in PLANES:
            if target<=start:continue
            survivors=hist_by_depth[target]['history'].astype(int)-1
            survives=np.zeros(n,bool);survives[survivors]=True
            for tag,mask in [('all',np.ones(len(a),bool)),('elastic_at_entry',a['prior_elastic100']>0),
                              ('clean_at_entry',a['prior_elastic100']==0)]:
                entry=a[mask];idx=entry['history'].astype(int)-1;missing=~survives[idx]
                terminal=h[idx];total=len(idx)
                # Categories use final outcomes, not invented event causes.
                cats={
                    'survived':survives[idx],
                    'stopped_with_elastic':missing&(terminal['fate']==12)&(terminal['fate_elastic100']>0),
                    'stopped_no_elastic':missing&(terminal['fate']==12)&(terminal['fate_elastic100']==0),
                    'inelastic_terminal':missing&(terminal['fate']==101),
                    'escaped':missing&np.isin(terminal['fate'],[14,900]),
                    'other':missing&~np.isin(terminal['fate'],[12,101,14,900])}
                assert sum(int(v.sum()) for v in cats.values())==total
                for fate,m in cats.items():
                    cohorts.append(dict(start=start,target=target,entry_tag=tag,outcome=fate,
                        entry_count=total,count=int(m.sum()),conditional_fraction=float(m.mean()),
                        source_fraction=float(m.sum()/n)))
    # Same FLUKA run: split measured continuous/local deposit by event history.
    bounds=np.r_[0.,PLANES,40.]
    for slab in range(1,14):
        width=bounds[slab]-bounds[slab-1]
        for tag in [0,1]:
            a=d[(d['slab']==slab)&(d['prior_elastic']==tag)]
            values=per_history(a['continuous_MeV']+a['local_MeV'],a['history'],n)
            dose_rows.append(dict(slab=slab,lo=bounds[slab-1],hi=bounds[slab],prior_elastic=tag,
                continuous_MeV_per_incident=float(a['continuous_MeV'].sum()/n),
                local_MeV_per_incident=float(a['local_MeV'].sum()/n),
                total_MeV_per_incident=float(values.mean()),dose_MeV_cm=float(values.mean()/width),
                dose_se=float(batch_se(values)/width),path_cm_per_incident=float(a['path_cm'].sum()/n)))
    cases={
        'original':ROOT/'water230_nonuniform_primary_verified/n41_alpha3',
        'sigma_only':ROOT/'original_equation_input_audit/pooled_g20_min11',
        'rel_T':ROOT/'local_coefficient_audit/pcg_controls/rel_T',
        'free_T':ROOT/'local_coefficient_audit/pcg_controls/free_electron_absolute_T',
        'lab_angle':ROOT/'local_coefficient_audit/pcg_controls/lab_angle',
        'rel_T_lab_angle':ROOT/'local_coefficient_audit/pcg_controls/rel_T_lab_angle'}
    z,w=np.polynomial.legendre.leggauss(12)
    nodes=E[:,None]+H/2*z;S=stopping(nodes)
    intS=H/2*np.sum(w*S,axis=1);intSz=H/2*np.sum(w*S*z,axis=1)
    mass_ledger=[]
    for name,folder in cases.items():
        assert json.loads((folder/'status.json').read_text())['complete']
        dose=load_csv(folder/'dose_components_audit.csv');steps=len(dose)
        m=np.memmap(folder/'primary_moments.bin',dtype='float64',mode='r',shape=(steps,500,8))
        manifest=json.loads((folder/'run_manifest.json').read_text())
        command=manifest['command']
        data_path=command[command.index('--data')+1]
        from pathlib import Path
        sigma=np.loadtxt(Path(data_path)/'cross_total.txt')
        assert sigma.shape==(500,)
        sigma_rate=H*np.einsum('ng,g->n',m[:,:,2],sigma)
        # Rate is integrated on actual saved states; endpoints plus splitting
        # make this a reconstruction, not an exact substep conservation ledger.
        for start in [6.,20.]:
            i0=round(start*steps/40)-1
            entry=hist_by_depth[start];idx=entry['history'].astype(int)-1
            for target in [20.,28.,30.,32.,32.56,32.9,33.2]:
                if target<=start:continue
                i1=round(target*steps/40)-1
                j0=H*m[i0,:,0].sum();j1=H*m[i1,:,0].sum()
                loss=float(np.trapezoid(sigma_rate[i0:i1+1],dx=40/steps))
                terminal=h[idx]
                # Use terminal outcome before target; keep E<1 / backscatter /
                # future outcomes separate instead of falsely calling them stop.
                dest=np.zeros(n,bool);dest[hist_by_depth[target]['history'].astype(int)-1]=True
                absent=~dest[idx]
                before=terminal['max_z_cm']<target
                inelastic=absent&before&(terminal['fate']==101)
                stop=absent&before&(terminal['fate']==12)
                escape=absent&before&np.isin(terminal['fate'],[14,900])
                remainder=absent&~(inelastic|stop|escape)
                mass_ledger.append(dict(case=name,start=start,target=target,solver_start_mass=float(j0),
                    solver_end_mass=float(j1),solver_total_loss=float(j0-j1),
                    solver_sigma_loss_trapezoid=loss,solver_other_loss=float(j0-j1-loss),
                    fluka_start_mass=len(entry)/n,fluka_end_mass=float(dest.sum()/n),
                    fluka_total_loss=float(absent.sum()/n),fluka_inelastic_before_target=float(inelastic.sum()/n),
                    fluka_stop_before_target=float(stop.sum()/n),fluka_escape_before_target=float(escape.sum()/n),
                    fluka_other_or_subthreshold=float(remainder.sum()/n)))
        for depth in PLANES:
            i=round(depth*steps/40)-1;F=m[i,:,0];f=m[i,:,1]
            mass=H*F.sum();mean=np.sum(H*E*F+H**2/6*f)/mass
            var=np.sum((H*E**2+H**3/12)*F+H**2*E/3*f)/mass-mean**2
            # Same S(E)/cos(theta) functional on actual solver and FLUKA states.
            proxy=float(intS@m[i,:,2]+intSz@m[i,:,3])
            no_angle=float(intS@F+intSz@f)
            ref=next(r for r in counts if r['depth']==depth)
            b=hist_by_depth[depth];ref_no_angle=float(stopping(b['energy_MeV']).sum()/n)
            count_term=(mass-ref['survival'])*proxy/mass
            spectrum_term=ref['survival']*(no_angle/mass-ref_no_angle/ref['survival'])
            angle_term=ref['survival']*((proxy-no_angle)/mass-(ref['stopping_proxy']-ref_no_angle)/ref['survival'])
            np.testing.assert_allclose(count_term+spectrum_term+angle_term,proxy-ref['stopping_proxy'],atol=2e-12)
            solver_rows.append(dict(case=name,depth=depth,J_mass=float(mass),mean=float(mean),variance=float(var),
                mean_tan2=float(m[i,:,4].sum()/F.sum()),negative_group_mass=float(H*np.minimum(F,0).sum()),
                stopping_proxy=proxy,primary_continuous=float(dose['primary_continuous'][i]),
                stopping_score_remainder=float(dose['primary_continuous'][i]-proxy)))
            decompositions.append(dict(case=name,depth=depth,solver_proxy=proxy,fluka_proxy=ref['stopping_proxy'],
                residual=proxy-ref['stopping_proxy'],count_term=float(count_term),spectrum_term=float(spectrum_term),
                angle_path_term=float(angle_term),solver_conditional_score=float(proxy/mass),
                fluka_conditional_score=float(ref['stopping_proxy']/ref['survival'])))
            for j in range(500):spectra.append(dict(origin=name,depth=depth,tag='all',energy=E[j],density=float(F[j])))
        # Slab averages compare genuine FLUKA deposit with unchanged solver score.
        x=dose['depth_cm'];dx=40/steps
        for slab in range(1,14):
            # Values are endpoint scores, so retain quadrature limitation.
            mask=(x>bounds[slab-1]+1e-8)&(x<=bounds[slab]+1e-8)
            total=float(dose['primary_continuous'][mask].sum()*dx)
            dose_rows.append(dict(slab=slab,lo=bounds[slab-1],hi=bounds[slab],prior_elastic=name,
                continuous_MeV_per_incident=total,local_MeV_per_incident=0.,total_MeV_per_incident=total,
                dose_MeV_cm=total/(bounds[slab]-bounds[slab-1]),dose_se=None,path_cm_per_incident=None))
    for name,rows in [('crossing_groups',group_rows),('crossing_totals',counts),('spectra',spectra),
                      ('cohort_outcomes',cohorts),('terminal_fates',fates),('tagged_dose',dose_rows),
                      ('solver_states',solver_rows),('stopping_proxy_decomposition',decompositions)]:csvout(name,rows)
    csvout('mass_loss_ledger',mass_ledger)
    fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    for tag in ['all','no_prior_elastic','prior_elastic']:
        a=[r for r in group_rows if r['tag']==tag]
        axes[0,0].plot(PLANES,[r['survival'] for r in a],'o-',label='FLUKA '+tag)
    for name in ['sigma_only','free_T','rel_T_lab_angle']:
        a=[r for r in solver_rows if r['case']==name]
        axes[0,0].plot(PLANES,[r['J_mass'] for r in a],label=name)
    axes[0,0].set(title='Crossing survival',xlabel='Depth (cm)',ylabel='Per incident primary')
    for ax,depth in zip(axes.flat[1:4],[6.,20.,32.56]):
        b=hist_by_depth[depth];median=np.median(b['energy_MeV'])
        for name,tag in [('FLUKA','all'),('FLUKA','no_prior_elastic'),('FLUKA','prior_elastic'),('free_T','all')]:
            a=[r for r in spectra if r['origin']==name and r['depth']==depth and r['tag']==tag]
            ax.plot(E,[r['density'] for r in a],label=name+' '+tag)
        ax.set(title=f'{depth:g} cm: absolute energy spectrum',xlim=(max(1,median-40),median+15),
               xlabel='Energy (MeV)',ylabel='Per incident / MeV')
    a=[r for r in decompositions if r['case']=='free_T']
    for key in ['residual','count_term','spectrum_term','angle_path_term']:
        axes[1,1].plot(PLANES,[r[key] for r in a],'o-',label=key)
    axes[1,1].set(title='Fixed-S stopping proxy attribution',xlabel='Depth (cm)',ylabel='MeV/cm')
    outcomes=['stopped_with_elastic','stopped_no_elastic','inelastic_terminal','escaped','other']
    for outcome in outcomes:
        a=[r for r in cohorts if r['start']==6 and r['entry_tag']=='all' and r['outcome']==outcome]
        axes[1,2].plot([r['target'] for r in a],[r['source_fraction'] for r in a],'o-',label=outcome)
    axes[1,2].set(title='6 cm cohort: absent at later plane',xlabel='Target depth (cm)',ylabel='Fraction of incident')
    for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(OUT/'history_attribution.pdf');fig.savefig(OUT/'history_attribution.png',dpi=160);plt.close(fig)
    write(OUT/'summary.json',dict(complete=True,histories=n,runs=[str(f) for f,_ in folders],
        repeated_forward_crossings_discarded=repeats,counts=counts,terminal_fates=fates,
        selected_decomposition=[r for r in decompositions if r['depth'] in [6,20,32.56]],
        selected_cohorts=[r for r in cohorts if r['start']==6 and r['target'] in [20,32.56] and r['entry_tag']=='all'],
        selected_mass_ledger=[r for r in mass_ledger if r['case']=='free_T' and r['start']==6 and r['target'] in [20,32.56]],
        limits=['Conditional event tags establish association, not a counterfactual removing elastic interactions.',
                'Stopping proxy uses the same unrestricted electronic S/cos for both states; it is not literal BEAMPART deposited dose.',
                'Solver has no transverse transport, finite projected angles, signed DG state. First-positive FLUKA crossings need not equal net current.',
                'Slab deposition tagged before/after first elastic includes continuous and ENDRAW local primary deposition; delta electrons not explicitly included.',
                'Coarse prepeak slabs and endpoint solver quadrature limit direct dose attribution. Tiny signed tails cannot be treated as probability.']))
    print(json.dumps(dict(histories=n,counts=counts,selected=[r for r in decompositions if r['case']=='free_T' and r['depth'] in [6,20,32.56]],
                         fates=fates,cohorts=[r for r in cohorts if r['start']==6 and r['target']==32.56 and r['entry_tag']=='all']),indent=2))


if __name__=='__main__':main()
