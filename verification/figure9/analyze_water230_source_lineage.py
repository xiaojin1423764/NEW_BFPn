#!/usr/bin/env python3
"""Join FLUKA primary nuclear events to stack records, then export a P1 control."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_water230_full_fine_t import ROOT, digest, write

BASE = ROOT/'results/water230-two-controls-20261215/elastic/elastic_on'
NG, EMIN, H = 500, 1., .518
CENTERS = EMIN+(np.arange(NG)+.5)*H


def read(folder):
    manifest = json.loads((folder/'manifest.json').read_text())
    tags = ('NUCLEAR_EVENTS','GEN_PROTONS','STACK_PROTONS','RESTART','PRIMARY_REMOVAL')
    def data(tag):
        name = f'lineage001_{tag}.csv'
        assert digest(folder/name) == manifest['files'][name], name
        return np.loadtxt(folder/name,delimiter=',',skiprows=1,ndmin=2)
    ev, gen, stack, restart, path = [data(tag) for tag in tags]
    np.testing.assert_array_equal(ev[:,1],np.arange(1,len(ev)+1))
    np.testing.assert_allclose(path[:,0],CENTERS,atol=1e-10,rtol=0)
    assert all(np.isfinite(a).all() for a in (ev,gen,stack,restart,path))
    assert np.all(gen[:,4] > 0) and np.all(ev[:,8] > 0)
    assert np.allclose([np.sum(ev[:,2]==100),np.sum(ev[:,2]==101)],path[:,4:6].sum(axis=0))
    pos = {(row[0],*row[4:7]): int(row[1]) for row in ev}
    assert len(pos) == len(ev)
    by_event = defaultdict(list)
    for i,r in enumerate(gen):
        by_event[int(r[0])].append(i)
    # GENSTK flags: 0 = ambiguous, 1 = continuation, 2 = new proton pushed
    # by STUPRF, 3 = other elastically emitted proton (stack status unresolved).
    label = np.zeros(len(gen),dtype=np.int8)
    no_match = 0
    new_tracks = set()
    for r in stack:
        n = pos.get((r[0],*r[5:8]))
        if n is None or ev[n-1,2] != 101:
            continue
        hits = [i for i in by_event[n] if gen[i,1] == r[1] and
                np.allclose(gen[i,[2,4,5,6,7]],r[[8,9,10,11,12]],rtol=0,atol=1e-8)]
        if len(hits) != 1:
            no_match += 1
            continue
        i = hits[0]
        assert label[i] == 0, (n,i)
        # NPPRMR is the interacting-particle flag; LOFLK read inside STUPRF
        # is provisional and deliberately not used for classification.
        label[i] = 1 if r[2] > 0 else 2
        if label[i] == 2:
            tag = (r[0], r[4])
            assert r[4] > 0 and tag not in new_tracks, tag
            new_tracks.add(tag)
    residual = []
    continuation_is_max = []
    for r in restart:
        n = int(r[1]); event = ev[n-1]
        assert r[0] == event[0]
        idx = np.array(by_event[n],dtype=int)
        if event[2] != 100 or not len(idx) or np.max(np.abs(event[4:7]-r[2:5])) > 1.e-7:
            continue
        d = np.abs(gen[idx,2]-r[5])
        order = np.argsort(d)
        if d[order[0]] <= .02 and (len(idx)==1 or d[order[1]]-d[order[0]]>.02):
            assert (label[idx] == 0).all()
            label[idx] = 3
            label[idx[order[0]]] = 1
            residual.append(d[order[0]])
            continuation_is_max.append(gen[idx[order[0]],2] == gen[idx,2].max())
    lead = np.zeros(len(gen),dtype=bool)
    for idx in by_event.values():
        lead[idx[int(np.argmax(gen[idx,2]))]] = True
    event = ev[gen[:,0].astype(int)-1]
    diag = dict(seed=manifest['seed'],histories=manifest['histories'], events_100=int(np.sum(ev[:,2]==100)),
                events_101=int(np.sum(ev[:,2]==101)), gen_101=int(np.sum(event[:,2]==101)),
                gen_101_ambiguous=int(np.sum((event[:,2]==101)&(label==0))),
                gen_101_continuation=int(np.sum((event[:,2]==101)&(label==1))),
                stack_101_without_match=no_match,
                primary_restarts_after_101=int(np.sum(ev[restart[:,1].astype(int)-1,2]==101)),
                elastic_matched_continuations=len(residual),
                elastic_continuations_that_are_highest_energy=int(sum(continuation_is_max)),
                max_restart_energy_match_abs_MeV=float(max(residual)))
    # Seed, event, code, incoming/outgoing energy, relative-angle cosine, product
    # weight, identity label, highest-energy comparison flag, lab direction.
    samples = np.column_stack((np.full(len(gen),manifest['seed']), gen[:,0],event[:,2],
                               event[:,7],gen[:,2:5],label,lead,gen[:,5:8]))
    return samples,diag,ev,path


def characteristics(r, event_weight, track_cm):
    w = r[:,6]
    n = w.sum()
    frac = np.divide(r[:,4],r[:,3])
    def weighted(v):
        return float(np.average(v,weights=w)) if n>0 else None
    # The cuboid deck uses the forward gnomonic chart u,v in [-1,1].
    # FLUKA's depth axis is z; x and y are the transverse directions.
    forward = r[:,11]>0
    chart = forward & (np.abs(r[:,9])<=r[:,11]) & (np.abs(r[:,10])<=r[:,11])
    return dict(protons=len(r), yield_per_event=float(n/event_weight), rate_per_cm=float(n/track_cm),
                mean_output_MeV=weighted(r[:,4]),mean_angle_deg=weighted(np.degrees(np.arccos(np.clip(r[:,5],-1,1)))),
                fraction_forward=weighted(forward),fraction_in_solver_chart=weighted(chart),
                rate_above_cutoff_in_chart_cm_inv=float(w[chart&(r[:,4]>=EMIN)].sum()/track_cm),
                kinetic_energy_in_chart_per_track_MeV_cm=float(np.dot(w[chart],r[chart,4])/track_cm),
                fraction_gt_90pct_parent=weighted(frac>.9),fraction_gt_99pct_parent=weighted(frac>.99),
                fraction_above_parent=weighted(frac>1),fraction_below_1_MeV=weighted(r[:,4]<1),
                energy_per_event_MeV=float(np.dot(w,r[:,4])/event_weight))


def export(work,samples,track):
    old = np.genfromtxt(BASE/'weak_source_energy_audit.csv',delimiter=',',names=True)
    np.testing.assert_array_equal(old['input_group'],np.arange(500))
    classified = samples[(samples[:,2]==101)&(samples[:,7]==2)]
    # Measured birth spectrum; interpolate across neighboring parent energies by
    # pooling within +/-2.5 MeV and mapping E_out/E_in back to the column centre.
    # The analysis still reports unsupported E_out > E_in events separately.
    fixed, measured, audit = [], [], []
    for j, ein in enumerate(CENTERS):
        mass = old['mean_mass'][j]
        k = np.abs(CENTERS-ein) <= 2.5
        near = classified[np.abs(classified[:,3]-ein) <= 2.5]
        estimate = len(near)
        # Match the sampled path to whole parent energy groups; centres separated
        # by <=2.5 MeV encompass the nine groups in k (full width 4.662 MeV).
        homogeneous = np.abs(classified[:,3]-ein) < (int(2.5/H)+.5)*H
        num = classified[homogeneous & (classified[:,4] >= EMIN),6].sum()
        rate = num / track[k].sum() if track[k].sum()>0 else 0.
        # Nearest measured parent window for rare unsampled energies. Only used
        # where measured-rate transport is already zero or the baseline is active.
        if estimate < 20:
            distances = np.abs(classified[:,3]-ein)
            near = classified[np.argpartition(distances,19)[:20]]
        energy = np.minimum(near[:,4]/near[:,3],1.)*ein
        valid = (near[:,4]>=EMIN)&(energy>=EMIN)
        dest = np.clip(np.floor((energy[valid]-EMIN)/H).astype(int),0,j)
        raw = np.bincount(dest,weights=near[valid,6],minlength=NG)
        if raw.sum()==0:
            raw[0]=1.
        prob = raw/raw.sum()
        for i in np.flatnonzero(prob):
            if mass > 0:
                fixed.append((j,i,mass*prob[i]))
            if rate > 0:
                measured.append((j,i,rate*prob[i]))
        audit.append((j,ein,estimate,mass,rate,np.dot(CENTERS,prob),np.sum((near[:,4]>near[:,3])&valid)))
    for name, data in [('fixed_rate_kernel.txt',fixed),('measured_rate_kernel.txt',measured)]:
        np.savetxt(work/name,np.asarray(data),fmt=['%d','%d','%.17g'],header='input_group output_group weighted_Q1_per_cm')
    np.savetxt(work/'energy_kernel_input.csv',audit,delimiter=',',fmt='%.14g',comments='',
               header='group,energy_MeV,sampled_protons,baseline_source_cm_inv,measured_inelastic_source_cm_inv,conditional_output_MeV,above_parent_products')


def export_joint(work,samples,track):
    """Full-angle joint birth rates for primary ICODE=101; no P1/P2 product."""
    r = samples[(samples[:,2]==101)&(samples[:,7]==2)]
    # Use exactly ten of the measured parent-energy groups in each interval so
    # nuclear products and primary path denominators have identical energy edges.
    ein_edges = EMIN+np.arange(0,NG+1,10)*H
    ratio_max = max(1.,np.ceil(np.max(r[:,4]/r[:,3])*50)/50)
    ratio_edges = np.arange(round(ratio_max*50)+1)/50
    mu_edges = np.linspace(-1.,1.,51)
    coords = np.column_stack((r[:,3],r[:,4]/r[:,3],np.clip(r[:,5],-1.,1.)))
    hist,_ = np.histogramdd(coords,bins=(ein_edges,ratio_edges,mu_edges),weights=r[:,6])
    assert abs(hist.sum()-r[:,6].sum())<1e-9
    lengths = track.reshape(-1,10).sum(axis=1)
    bins = np.argwhere(hist>0)
    i,j,k = bins.T
    w = hist[i,j,k]
    values = np.column_stack((ein_edges[i],ein_edges[i+1],ratio_edges[j],ratio_edges[j+1],
                              mu_edges[k],mu_edges[k+1],w,lengths[i],w/lengths[i]))
    assert np.isfinite(values).all()
    np.savetxt(work/'joint_inelastic_birth_rate.csv',values,fmt='%.15g',delimiter=',',comments='',
        header=('parent_E_lo_MeV,parent_E_hi_MeV,outgoing_over_parent_lo,outgoing_over_parent_hi,'
                'relative_cos_lo,relative_cos_hi,weighted_births,parent_track_cm,rate_per_cm_per_bin'))


def draw(work,samples):
    fig,ax=plt.subplots(1,2,figsize=(10.8,4.2),layout='constrained')
    upper=samples[samples[:,3]>=225]
    for title,sel,c in [ ('101: new protons',(upper[:,2]==101)&(upper[:,7]==2),'#007f86'),
                         ('101: highest-energy proton',(upper[:,2]==101)&(upper[:,8]==1),'#db7a30'),
                         ('100: identified primary continuation',(upper[:,2]==100)&(upper[:,7]==1),'#743a83')]:
        r=upper[sel]
        ax[0].hist(r[:,4]/r[:,3],np.linspace(0,1.01,102),weights=r[:,6]/r[:,6].sum(),
                   histtype='step',label=title,color=c,linewidth=1.4)
        ax[1].hist(np.degrees(np.arccos(np.clip(r[:,5],-1,1))),np.linspace(0,180,73),
                   weights=r[:,6]/r[:,6].sum(),histtype='step',label=title,color=c,linewidth=1.4)
    for a,l in zip(ax,['Outgoing / incoming kinetic energy','Angle relative to incoming proton (deg)']):
        a.set(xlabel=l,ylabel='Proton probability per bin',yscale='log',ylim=(2e-5,2));a.grid(alpha=.25);a.legend(fontsize=7)
    fig.suptitle('FLUKA Water230: primary events at incoming energy ≥225 MeV')
    fig.savefig(work/'lineage_spectrum.pdf');plt.close(fig)



def check_transport_and_recoil(folder, originals):
    manifest = json.loads((folder/'manifest.json').read_text())
    def load(path,name):
        file = path/f'lineage001_{name}.csv'
        expected = json.loads((path/'manifest.json').read_text())['files'][file.name]
        assert digest(file)==expected
        return np.loadtxt(file,delimiter=',',skiprows=1,ndmin=2)
    original = originals/str(manifest['seed'])
    ev,stack,gen,rest,prompt,start = [load(folder,n) for n in (
        'NUCLEAR_EVENTS','STACK_PROTONS','GEN_PROTONS','RESTART','PROMPT_RECOIL','TRANSPORT_START')]
    for name, rows in [('NUCLEAR_EVENTS',ev),('GEN_PROTONS',gen),('RESTART',rest)]:
        np.testing.assert_array_equal(rows,load(original,name)[:len(rows)])
    # Match newly assigned track ID at actual transport, not provisional LOFLK.
    coords = {(r[0],*r[4:7]):r for r in ev}
    expected = {}
    for r in stack:
        event = coords.get((r[0],*r[5:8]))
        if event is not None and event[2]==101 and r[2]==0:
            key = (r[0],r[4])
            assert key not in expected
            expected[key] = r
    starts = {}
    for r in start:
        key=(r[0],r[1])
        if key in expected:
            assert key not in starts
            assert r[2] == 2
            np.testing.assert_allclose(r[3:6],expected[key][5:8],rtol=0,atol=1e-7)
            starts[key]=r
    all_high = sum(r[8]>=1 for r in expected.values())
    transported_high = sum(expected[k][8]>=1 for k in starts)
    assert transported_high/all_high > .999
    out=dict(histories=manifest['histories'],seed=manifest['seed'],nuclear_events_identical_to_original_prefix=True,
             stack_identified_new_protons=len(expected),observed_generation_2_starts=len(starts),
             stack_identified_at_or_above_1_MeV=int(all_high),observed_gen_2_at_or_above_1_MeV=int(transported_high))
    prompt_curve = np.zeros(80)
    parent_curve = np.zeros(80)
    births_curve = np.zeros(80)
    edges = np.linspace(0,40,81)
    for code in (100,101):
        selected=np.array([r for r in prompt if r[1]==code-90])
        e=ev[ev[:,2]==code]
        matched=[]
        for r in selected:
            event = coords.get((r[0],*r[2:5]))
            if event is not None and event[2]==code:
                matched.append(r)
        out[str(code)] = dict(recorded=len(selected),paired=len(matched),events=len(e))
        if not matched:
            continue
        r=np.asarray(matched)
        if code == 101:
            norm = manifest['histories']*.5
            prompt_curve = np.histogram(r[:,4],edges,weights=r[:,5]*r[:,6])[0]/norm
            parent_curve = np.histogram(e[:,6],edges,weights=e[:,7]*e[:,8])[0]/norm
            parents = ev[gen[:,0].astype(int)-1]
            born = parents[:,2]==101
            births_curve = np.histogram(parents[born,6],edges,weights=gen[born,2]*gen[born,4])[0]/norm
            birth_energy=float(births_curve.sum()*.5)
            out[str(code)]['new_proton_birth_kinetic_MeV_per_incident']=birth_energy
        local=np.dot(r[:,5],r[:,6]);parent=np.dot(e[:,7],e[:,8])
        out[str(code)].update(prompt_local_MeV_per_incident=float(local/manifest['histories']),
               local_MeV_per_primary_nuclear_event=float(local/e[:,8].sum()),
               incoming_kinetic_MeV_per_incident=float(parent/manifest['histories']),
               fraction_of_parent_kinetic_energy=float(local/parent),
               scope='Coordinate-paired ENDRAW recoil deposition only; not total nuclear deposition.')
    return out, prompt_curve, parent_curve, births_curve


def summarize_recoil(check, originals, out):
    folders = [check] if (check/'manifest.json').exists() else sorted(p for p in check.iterdir() if (p/'manifest.json').exists())
    results = [check_transport_and_recoil(p,originals) for p in folders]
    prompts = np.stack([r[1] for r in results])
    parents = np.stack([r[2] for r in results])
    births = np.stack([r[3] for r in results])
    mean_p, mean_e, mean_b = prompts.mean(0), parents.mean(0), births.mean(0)
    def se(v):
        return v.std(0,ddof=1)/np.sqrt(len(v)) if len(v)>1 else np.full(v.shape[1],np.nan)
    x=np.arange(80)*.5+.25
    np.savetxt(out/'prompt_recoil_depth.csv',np.column_stack((x,mean_p,se(prompts),mean_e,se(parents),mean_b,se(births))),
        delimiter=',',comments='',header=('depth_center_cm,local_prompt_mev_cm,local_prompt_se,'
        'parent_kinetic_removed_mev_cm,parent_removed_se,new_proton_birth_kinetic_mev_cm,new_proton_birth_se'))
    write(out/'recoil_and_generation_crosscheck.json',dict(seeds=[r[0] for r in results],
        prompt_total_MeV_per_incident=float(mean_p.sum()*.5),
        parent_kinetic_at_events_MeV_per_incident=float(mean_e.sum()*.5),
        new_proton_birth_kinetic_MeV_per_incident=float(mean_b.sum()*.5),
        energy_not_partitioned_by_these_scores_MeV_per_incident=float((mean_e-mean_b-mean_p).sum()*.5),
        note='Difference includes other products and nuclear energy terms; it is not local deposition.',
        prompt_peak_MeV_per_cm=float(mean_p.max()),
        prompt_near_32_5_MeV_per_cm=[float(v) for v in mean_p[np.isin(x,[32.25,32.75])]]))
    fig,ax=plt.subplots(figsize=(7.5,4.3),layout='constrained')
    for y,lab,color in [(mean_e,'Parent kinetic energy removed at event','#cf621d'),
                        (mean_b,'Kinetic energy of protons at birth','#007f86'),
                        (mean_p,'Prompt local recoil deposition (ENDRAW)','#762887')]:
        ax.plot(x,np.where(y>0,y,np.nan),label=lab,color=color)
    ax.set(xlabel='Primary inelastic event depth (cm)',ylabel='MeV/cm per incident proton',
           yscale='log',xlim=(0,40),title='Water230: energy scored at primary inelastic events')
    ax.grid(alpha=.25);ax.legend();fig.savefig(out/'event_recoil_budget.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('events',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--crosscheck',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[read(f) for f in sorted(a.events.iterdir()) if (f/'manifest.json').is_file()]
    if not rows:
        raise RuntimeError('No complete FLUKA seed')
    samples=np.concatenate([x[0] for x in rows]);ev=np.concatenate([x[2] for x in rows]);track=np.sum([x[3][:,1] for x in rows],axis=0)
    report=dict(seeds=[x[1] for x in rows],windows={})
    for lo,hi in [(1,231),(25,50),(50,100),(100,150),(150,200),(200,225),(225,231),(229,231)]:
        key=f'{lo}-{hi}';report['windows'][key]={}
        t=track[(CENTERS>=lo)&(CENTERS<hi)].sum()
        for code in (100,101):
            e=ev[(ev[:,2]==code)&(ev[:,7]>=lo)&(ev[:,7]<hi)]
            n=e[:,8].sum()
            assert n>0 and t>0
            r=samples[(samples[:,2]==code)&(samples[:,3]>=lo)&(samples[:,3]<hi)]
            split=dict(all=np.ones(len(r),dtype=bool),highest_energy=r[:,8]==1,
                       continuation=r[:,7]==1,new_proton=r[:,7]==2,
                       other_elastic=r[:,7]==3,ambiguous=r[:,7]==0)
            report['windows'][key][str(code)]={'events':len(e),'track_cm':float(t),
                **{k:characteristics(r[v],n,t) for k,v in split.items()}}
    near = samples[(samples[:,2]==101)&(samples[:,7]==2)&(samples[:,3]>=225)&(samples[:,3]<231)]
    ratio = near[:,4]/near[:,3]
    chart = (near[:,11]>0)&(np.abs(near[:,9])<=near[:,11])&(np.abs(near[:,10])<=near[:,11])
    report['angle_energy_summary_225_to_231'] = dict(
        Pearson_energy_ratio_relative_cos=float(np.corrcoef(ratio,near[:,5])[0,1]),
        full_angle_fraction_gt_90pct_parent=float(np.average(ratio>.9,weights=near[:,6])),
        chart_fraction_gt_90pct_parent=float(np.average(ratio[chart]>.9,weights=near[chart,6])))
    report['angle_energy_225_to_231'] = []
    for lo,hi in [(0,.1),(.1,.25),(.25,.5),(.5,.75),(.75,.9),(.9,1.01)]:
        ratio = near[:,4]/near[:,3]
        r = near[(ratio>=lo)&(ratio<hi)]
        row = characteristics(r,1.,1.)
        row = {k:v for k,v in row.items() if k not in ('yield_per_event','rate_per_cm','energy_per_event_MeV',
                   'rate_above_cutoff_in_chart_cm_inv','kinetic_energy_in_chart_per_track_MeV_cm')}
        report['angle_energy_225_to_231'].append(dict(low_ratio=lo,high_ratio=hi,**row))
    report['seed_estimates_225_to_231'] = []
    for sr,diag,events,path in rows:
        r = sr[(sr[:,2]==101)&(sr[:,7]==2)&(sr[:,3]>=225)&(sr[:,3]<231)]
        e = events[(events[:,2]==101)&(events[:,7]>=225)&(events[:,7]<231)]
        t = path[(CENTERS>=225)&(CENTERS<231),1].sum()
        report['seed_estimates_225_to_231'].append(dict(seed=diag['seed'],**characteristics(r,e[:,8].sum(),t)))
    cmd = json.loads((BASE/'run_manifest.json').read_text())['command']
    dirs = [Path(cmd[cmd.index(option)+1]) for option in ('--data','--secondary-data')]
    ref = np.genfromtxt(BASE/'weak_source_energy_audit.csv',delimiter=',',names=True)
    bay = 442
    shape,scale,_ = np.loadtxt(dirs[1]/'data_cross.txt')[bay]
    provenance={}
    for name in ('data_cross.txt','cross_total.txt'):
        f,g = [d/name for d in dirs];x,y = np.loadtxt(f),np.loadtxt(g)
        provenance[name]=dict(primary_path=str(f),active_secondary_path=str(g),primary_sha256=digest(f),
                              active_secondary_sha256=digest(g),identical_numeric=bool(np.array_equal(x,y)),
                              differing_values=int(np.count_nonzero(x!=y)),shape=list(x.shape))
    def legacy_retains(fraction):
        mean = ref['mu_MeV'][bay]
        return float(-math.expm1(-(1-fraction)*CENTERS[bay]/mean)/
                     -math.expm1(-(CENTERS[bay]-EMIN)/mean))
    stop_path = Path(cmd[cmd.index('--stopping-table')+1])
    stop = np.loadtxt(stop_path,delimiter=',',skiprows=1)
    ein = stop[:,0]
    inv = 1/stop[:,1]
    range1 = np.r_[0,np.cumsum(np.diff(ein)*(inv[1:]+inv[:-1])/2)]
    new_birth_residual_path = np.interp(near[:,4],ein,range1)
    report['straight_ahead_CSDA_scale'] = dict(
        stopping_sha256=digest(stop_path),energy_cutoff_MeV=EMIN,
        old_group_442_primary_residual_cm=float(np.interp(CENTERS[bay],ein,range1)),
        old_group_442_at_output_mean_residual_cm=float(np.interp(ref['mean_output_MeV'][bay],ein,range1)),
        measured_225_to_231_parent_window_mean_secondary_residual_cm=float(np.average(new_birth_residual_path,weights=near[:,6])),
        scope='Scale illustration from integral of inverse S; excludes angular projection, straggling, escape and further reactions.')
    report['legacy_table'] = dict(provenance=provenance, parent_group=bay, incoming_center_MeV=float(CENTERS[bay]),
        rate_cm_inv=float(ref['mean_mass'][bay]), loss_scale_MeV=float(ref['mu_MeV'][bay]),
        output_mean_MeV=float(ref['mean_output_MeV'][bay]),angular_gamma_mean_deg=float(shape*scale),
        continuous_law_fraction_gt_99pct_parent_at_group_center=legacy_retains(.99))
    if a.crosscheck:
        summarize_recoil(a.crosscheck,a.events,a.out)
    write(a.out/'lineage_summary.json',report)
    draw(a.out,samples)
    assert all(x[1]['gen_101_continuation']==0 and x[1]['primary_restarts_after_101']==0 for x in rows)
    assert all(x[1]['gen_101_ambiguous']<.01*x[1]['gen_101'] for x in rows)
    export(a.out,samples,track)
    export_joint(a.out,samples,track)


if __name__=='__main__':
    main()
