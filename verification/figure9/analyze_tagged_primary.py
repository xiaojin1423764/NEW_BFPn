"""Identify the measured low-energy primary tail by preceding event type."""
import csv
import json

import numpy as np

from build_consistent_angle_source import OUT
from run_low_energy_stopping_audit import ROOT,write
from analyze_water_dst import normalized
from diagnose_nonuniform_fluka_bias import stats


def main():
    folder=OUT/'fluka_primary_tagged'
    assert json.loads((folder/'status.json').read_text())['complete']
    a=np.genfromtxt(folder/'tagged001_PRIMARY_CROSSINGS.csv',delimiter=',',names=True)
    e=np.genfromtxt(folder/'tagged001_PRIMARY_EVENTS.csv',delimiter=',',names=True)
    assert (a['generation']==1).all() and (a['particle']==1).all()
    rows=[]
    for depth in np.unique(a['depth_cm']):
        b=a[(a['depth_cm']==depth)&(a['energy_MeV']>=1)]
        median=np.median(b['energy_MeV'])
        tail=b[b['energy_MeV']<median-10]
        clean=b[b['prior_elastic100']==0];elastic=b[b['prior_elastic100']>0]
        rows.append({'depth_cm':float(depth),'survival':len(b)/200000,
                     'fraction_prior_elastic':len(elastic)/len(b),
                     'tail_count_E_below_median_minus10':len(tail),
                     'fraction_tail':len(tail)/len(b),
                     'fraction_tail_with_prior_elastic':float(np.mean(tail['prior_elastic100']>0)) if len(tail) else None,
                     'no_elastic_mean':float(clean['energy_MeV'].mean()),'no_elastic_variance':float(clean['energy_MeV'].var()),
                     'elastic_mean':float(elastic['energy_MeV'].mean()),'elastic_variance':float(elastic['energy_MeV'].var()),
                     'count_prior_inelastic101':int(np.count_nonzero(b['prior_inelastic101']))})
    with (OUT/'tagged_primary_tail.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert sum(r['count_prior_inelastic101'] for r in rows)==0
    # Evaluate independent event-rate candidate without fitting its amplitude.
    candidate=OUT/'primary_event_sigma'
    d=np.genfromtxt(candidate/'dose_components_audit.csv',delimiter=',',names=True)
    ref=np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt')
    err=100*(normalized(d['primary_continuous'])-np.interp(d['depth_cm'],ref[:,0],normalized(ref[:,1])))
    metrics={**stats(d['depth_cm'],d['primary_continuous']),
             'full_mae_pp':float(abs(err).mean()),'full_rmse_pp':float(np.sqrt(np.mean(err**2))),
             'plateau_mae_pp':float(abs(err[(d['depth_cm']>0)&(d['depth_cm']<6)]).mean()),
             'plateau_rmse_pp':float(np.sqrt(np.mean(err[(d['depth_cm']>0)&(d['depth_cm']<6)]**2)))}
    moments=np.memmap(candidate/'primary_moments.bin',dtype='float64',mode='r',shape=(2000,500,8))
    comparison=json.loads((OUT/'primary_crossing_summary.json').read_text())['rows']
    states=[]
    for r in comparison:
        i=round(r['depth_cm']/.02)-1
        states.append({'depth_cm':r['depth_cm'],'FLUKA_survival':r['fluka_survival_Ege1'],
                       'original_solver_survival':r['solver_J_mass'],
                       'event_rate_solver_survival':float(moments[i,:,0].sum()*259/500)})
    write(OUT/'tagged_primary_summary.json',{'complete':True,'tail_rows':rows,
          'event_candidate_metrics':metrics,'survival_control':states,
          'counts':{str(code):int(np.sum(e['icode']==code)) for code in (100,101,103)},
          'interpretation':'Direct association: early low-energy tail is concentrated in primary histories with nuclear elastic ICODE100. Nonelastic event-rate replacement fixes early survival but not all depth-dependent survival or normalized shape. Elastic nonlocal energy transfer/angle and early rangeout must be represented, not replaced by a global Gaussian T multiplier. Highest outgoing proton is not assumed to identify original projectile; a future transition operator needs explicit continuation labels.'})
    print(json.dumps({'metrics':metrics,'tail_rows':rows[:4],'survival':states[:4]},indent=2))


if __name__=='__main__':main()
