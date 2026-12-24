"""Measure unrestricted proton energy-loss variance on a dense water grid."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from analyze_eq2_thin_foil import BATCH, batch_sums, describe, load_run
from run_local_coefficient_audit import FLUKA, OUT as EXACT, SCORER, input_text
from verify_straggling_theory import original_t


ROOT = Path(__file__).resolve().parent
OUT = ROOT/'measured_T_repair'/'fine_water_T'
STOP = ROOT/'fluka_unrestricted_stopping/water/paper_water_230_stopping001_PWATER_GETLET.csv'
PREV = OUT.parent/'nominal_T_scale.csv'
ENERGIES = (1,1.25,1.5,1.75,2,2.5,3,4,5,6,7.5,10,12.5,15,20,25,30,40,45,50,60,80,
            100,120,150,175,200,215,230,245,260)
EXTRA_THICKNESS = (1,2,5,25,45,100,230)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def plan():
    table = np.genfromtxt(STOP,delimiter=',',names=True)
    for i, e in enumerate(ENERGIES):
        s = float(np.interp(e,table['energy_MeV'],table['stopping_MeV_per_cm']))
        # Limit the predicted loss to 1.5% of incident energy even in the long foil.
        long = min(.03,.015*e/s)
        fractions = (.35,.65,1) if e in EXTRA_THICKNESS else (.35,1)
        for j, frac in enumerate(fractions):
            t = float(f'{frac*long:.6g}')  # same precision as input_text's :g field
            n = (150000 if frac >= .65 else 100000) if e < 40 else (300000 if frac >= .65 else 200000)
            if e in (100,230) and frac == 1:
                n = 500000
            # Add a higher-statistics, third independent seed throughout the
            # upper-energy band, where rare hard collisions drive the variance.
            for repeat in range(3 if e >= 175 else 2):
                seed = 8410021 + 2003*i + 307*j + 43*repeat
                yield dict(energy_MeV=e,thickness_cm=t,material='water',histories=500000 if repeat==2 else n,
                           seed=seed,size_fraction=frac,expected_loss_fraction=s*t/e)


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def acquire(case, binary_sha, scorer_sha):
    e,t,n,seed = (case[k] for k in ('energy_MeV','thickness_cm','histories','seed'))
    folder = OUT/'results'/f'e{e:g}_t{t:g}_n{n}_s{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    inp, raw = folder/'local.inp',folder/'local001_LOCAL.csv'
    status_path, report_path = folder/'status.json',folder/'batch_sums.npy'
    manifest_path = folder/'manifest.json'
    text = input_text(e,t,n,seed)
    cmd = [str(FLUKA/'bin/rfluka'),'-e',str(EXACT/'fluka_local'),'-M','1','local']
    manifest = dict(**case,command=cmd,binary_sha256=binary_sha,scorer_sha256=scorer_sha)
    if status_path.exists():
        prior = json.loads(manifest_path.read_text())
        status = json.loads(status_path.read_text())
        if (any(prior[k]!=v for k,v in manifest.items()) or inp.read_text()!=text
                or not status['complete'] or status['batches_sha256']!=sha(report_path)
                or status['csv_sha256']!=sha(raw)):
            raise ValueError(f'Existing inputs or data changed: {folder}')
        return case,np.load(report_path)
    if raw.exists():
        if inp.read_text()!=text or any(json.loads(manifest_path.read_text())[k]!=v for k,v in manifest.items()):
            raise ValueError(f'Unexpected prior output in {folder}')
    else:
        inp.write_text(text)
        write_json(manifest_path,dict(**manifest,input_sha256=sha(inp)))
        with (folder/'run.log').open('w') as log:
            subprocess.run(cmd,cwd=folder,env=dict(os.environ,FLUPRO=str(FLUKA)),
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    status = dict(complete=True,csv_sha256=sha(raw))
    a = load_run(folder,manifest,status)
    label, blocks, max_loss = next(batch_sums(a,t))
    assert label=='no_nuclear'
    if blocks[:,0].sum() < .995*n:
        raise ValueError(f'Thin-foil selection lost more than 0.5% of histories: {folder}')
    np.save(report_path,blocks)
    write_json(status_path,dict(**status,batches_sha256=sha(report_path),max_selected_loss_MeV=max_loss))
    return case,blocks


def estimate(blocks, thickness):
    totals = blocks.sum(axis=0)
    m = describe(totals,thickness)
    loo = describe(totals-blocks,thickness)
    se = np.std(loo['T'])*np.sqrt(len(blocks)-1)
    # A sensitivity to small path variations; the primary estimate uses total loss.
    n,x,x2,_,_,_,z,z2,_,xz,*_ = totals
    mean_path = thickness+z/n
    adjusted = (x2/n-(x/n)**2 - 2*m['S']*(xz/n-x*z/n**2)
                + m['S']**2*(z2/n-(z/n)**2))/mean_path
    return dict(n=int(n),mean_path_cm=mean_path,S=m['S'],T=m['T'],T_se=se,
                T_path_adjusted=adjusted,delta_fraction=m['delta_frac'],K3=m['K3'])


def synthesize(data):
    pooled, seeds, energy_rows = [],[],[]
    old = np.genfromtxt(PREV,delimiter=',',names=True)
    for e in sorted({c['energy_MeV'] for c,b in data}):
        cases = [(c,b) for c,b in data if c['energy_MeV']==e]
        layers=[]
        ref=original_t(e,'water')
        old_nominal=ref*np.interp(e,old['energy_MeV'],old['scale'])
        for t in sorted({c['thickness_cm'] for c,b in cases}):
            subset=[(c,b) for c,b in cases if c['thickness_cm']==t]
            for c,b in subset:
                seeds.append(dict(**c,**estimate(b,t)))
            blocks=np.concatenate([b for c,b in subset])
            est=estimate(blocks,t)
            layers.append(dict(energy_MeV=e,thickness_cm=t,histories=len(blocks)*BATCH,**est,
                               mean_loss_fraction=est['mean_path_cm']*est['S']/e))
        pooled.extend(layers)
        y=np.array([r['T'] for r in layers])
        p=np.array([r['mean_path_cm'] for r in layers])
        err=np.array([r['T_se'] for r in layers])
        # Fit a leading path-length correction without constraining its sign.
        a=np.column_stack((np.ones_like(p),p/p[-1]))/err[:,None]
        cov=np.linalg.inv(a.T@a)
        extrap,slope=np.linalg.lstsq(a,y/err,rcond=None)[0]
        chi2=np.sum((a@[extrap,slope]-y/err)**2)
        bias_se=np.hypot(err[0],err[-1])
        energy_rows.append(dict(energy_MeV=e,T_original=ref,T_previous=old_nominal,
                                T_long=y[-1],T_long_se=err[-1],T_short=y[0],T_short_se=err[0],
                                T_zero_path=extrap,T_zero_path_se=np.sqrt(cov[0,0]),
                                slope_chi2=chi2,slope_dof=len(y)-2,
                                short_long_difference_z=(y[0]-y[-1])/bias_se,
                                fine_over_original=extrap/ref,fine_over_previous=extrap/old_nominal))
    for file,rows in [('layers.csv',pooled),('per_seed.csv',seeds),('T_energy_nodes.csv',energy_rows)]:
        save_csv(OUT/file,rows)
    e=np.linspace(1,260,10001)
    for key,label in [('T_zero_path','zero_path'),('T_long','long_foil')]:
        values=np.interp(e,[r['energy_MeV'] for r in energy_rows],[r[key] for r in energy_rows])
        np.savetxt(OUT/f'{label}_absolute_T.csv',np.column_stack((e,values)),delimiter=',',
                   header='energy_MeV,straggling_MeV2_per_cm',comments='')
    return energy_rows,pooled


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=6)
    args=parser.parse_args()
    cases=list(plan())
    old=json.loads((EXACT/'e230_t0.02_n500000_s3231207/manifest.json').read_text())
    binary,scorer=EXACT/'fluka_local',EXACT/'local.f'
    binary_sha,scorer_sha=sha(binary),sha(scorer)
    if scorer.read_text()!=SCORER or binary_sha!=old['binary_sha256'] or scorer_sha!=old['scorer_sha256']:
        raise ValueError('Existing FLUKA scorer is not the audited exact-mass scorer')
    start=time.monotonic()
    print(f'{len(cases)} jobs, {sum(c["histories"] for c in cases):,} histories',flush=True)
    data=[]
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for number,result in enumerate(executor.map(lambda c:acquire(c,binary_sha,scorer_sha),cases),1):
            data.append(result)
            if number%10==0 or number==len(cases):
                print(f'Completed {number}/{len(cases)}',flush=True)
    rows,layers=synthesize(data)
    write_json(OUT/'summary.json',dict(runs=len(cases),histories=sum(c['histories'] for c in cases),
               accepted=sum(r['n'] for r in layers),energy_points=len(rows),seconds=time.monotonic()-start,
               stopping_sha256=sha(STOP),previous_t_scale_sha256=sha(PREV)))
    for r in rows:
        print(f"{r['energy_MeV']:6g} MeV {r['T_zero_path']:.6f} ± {r['T_zero_path_se']:.6f} "
              f"MeV²/cm; prior ratio {r['fine_over_previous']:.5f}")


if __name__=='__main__':
    main()
