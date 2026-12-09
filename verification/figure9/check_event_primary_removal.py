"""Event-rate-derived primary control, without fitting an IDD target."""
import csv
import json
import os
import shutil
import subprocess
import time

import numpy as np

from build_consistent_angle_source import OUT
from run_low_energy_stopping_audit import ROOT,write,digest


def main():
    folder=OUT/'primary_event_sigma';folder.mkdir(exist_ok=True)
    raw=OUT/'fluka_removal_usdraw/water_removal001_PRIMARY_REMOVAL.csv'
    a=np.genfromtxt(raw,delimiter=',',names=True)
    original=ROOT.parents[2]/'BFPn_GPU/BFPn_CPU_Solver/water'
    sigma=np.loadtxt(original/'cross_total.txt');assert len(sigma)==len(a)==500
    group=20;rows=[]
    for start in range(0,500,group):
        b=a[start:start+group];length=b['track_length_cm'].sum();endpoint=b['track_length_endpoint_cm'].sum()
        events=b['inelastic_101_count'].sum()
        rows.append({'energy_MeV':float(b['energy_mid_mev'].mean()),'track_length':float(length),
                     'sigma101':float(events/length) if length else 0,
                     'sigma101_endpoint':float(events/endpoint) if endpoint else 0,
                     'sigma100':float(b['elastic_100_count'].sum()/length) if length else 0,
                     'events101':int(events),'poisson_relative_se':float(1/np.sqrt(events)) if events else None,
                     'original_sigma_track_weighted':float(np.sum(sigma[start:start+group]*b['track_length_cm'])/length) if length else 0})
    with (folder/'event_rate_bins.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    reliable=[r for r in rows if r['events101']>=100 and r['energy_MeV']>=30]
    E=a['energy_mid_mev'];centers=np.array([r['energy_MeV'] for r in reliable]);rates=np.array([r['sigma101'] for r in reliable])
    candidate=sigma.copy()
    use=(E>=centers[0])&(E<=centers[-1])
    candidate[use]=np.interp(E[use],centers,rates)
    # Extrapolate only the few upper half-bin energies <=230 MeV; beam tails
    # beyond last measured reliable bin retain existing input rather than
    # inventing a high-energy cross section.
    inputs=folder/'input';inputs.mkdir(exist_ok=True)
    shutil.copyfile(original/'data_cross.txt',inputs/'data_cross.txt')
    np.savetxt(inputs/'cross_total.txt',candidate,fmt='%.17g')
    template=json.loads((ROOT/'water230_nonuniform_primary_verified/n41_alpha3/run_manifest.json').read_text())
    cmd=template['command'].copy()
    cmd[cmd.index('--data')+1]=str(inputs)
    cmd[cmd.index('--output-dir')+1]=str(folder)
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',BFPN_ANGLE_MESH_ALPHA='3',BFPN_FULL_MODEL_CAPTURE='1')
    write(folder/'run_manifest.json',{'command':cmd,'environment':{k:v for k,v in env.items() if k.startswith('BFPN_')},
          'binary_sha256':digest(cmd[0]),'event_csv_sha256':digest(raw),
          'input_hashes':{str(p):digest(p) for p in inputs.iterdir()},
          'source':'ICODE101 count / reconstructed primary track length, grouped20 cells, >=100 events; interpolation only inside reliable energies, baseline outside. Water density1. No IDD fit, no scaling coefficient.',
          'limits':'Experimental primary-only control. All ICODE101 events treated as removal for this test; does not yet prove BEAMPART equivalence or model elastic nuclear events/energy tails.'})
    start=time.monotonic();write(folder/'status.json',{'complete':False})
    with (folder/'run.log').open('w') as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(d)==2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    audits=[dict(v.split('=',1) for v in line.split() if '=' in v) for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for r in audits:
        assert float(r['max_true_rel'])<1e-9
        assert all(int(r[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
    write(folder/'status.json',{'complete':True,'seconds':time.monotonic()-start,'pcg_audits':audits})
    print('Completed event primary control',flush=True)


if __name__=='__main__':main()
