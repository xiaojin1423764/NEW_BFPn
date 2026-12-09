"""Gated legacy regression and probability-kernel coupled grid controls."""
import json
import os
import subprocess
import time

import numpy as np

from build_consistent_angle_source import OUT
from run_low_energy_stopping_audit import ROOT, write, digest


def run(label,n=41,enabled=False,steps=2000):
    folder=OUT/label
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        return folder
    folder.mkdir(exist_ok=True)
    template=json.loads((ROOT/'three_bias_sources_checked/energy_ledger/coupled_no_transport_baseline/run_manifest.json').read_text())
    binary=OUT/'build_parallel/bfp_full_metric_solver'
    if not binary.exists():binary=OUT/'build/bfp_full_metric_solver'
    command=template['command'].copy();command[0]=str(binary);command[1]=str(steps)
    for flag,val in (('--nmu',n),('--nom',n),('--output-dir',folder),('--time',steps*.02),('--lx',steps*.02)):
        command[command.index(flag)+1]=str(val)
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',BFPN_ANGLE_MESH_ALPHA='3')
    if enabled:
        env.update(BFPN_RADIAL_GAMMA_TABLE=str(OUT/'radial_gamma_n64.txt'),BFPN_RADIAL_AZIMUTHS='128')
    write(folder/'run_manifest.json',{'command':command,'environment':{k:v for k,v in env.items() if k.startswith('BFPN_')},
          'binary_sha256':digest(command[0]),'radial_sha256':digest(OUT/'radial_gamma_n64.txt') if enabled else None,
          'scope':'Coupled primary+secondary no transverse transport, isolated angular conditional probability experiment; not production physical correction.'})
    write(folder/'status.json',{'complete':False,'started':time.time()})
    print('Start '+label,flush=True);start=time.monotonic()
    with (folder/'run.log').open('w') as log:
        p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',{'pid':p.pid})
        assert p.wait()==0
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(d)==steps and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    audits=[dict(v.split('=',1) for v in line.split() if '=' in v) for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for a in audits:
        assert float(a['max_true_rel'])<1e-9
        assert all(int(a[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
    if enabled:
        if n in (41,61):
            reference=ROOT/'water230_nonuniform_primary_verified'/f'n{n}_alpha3/dose_components_audit.csv'
            baseline=np.genfromtxt(reference,delimiter=',',names=True)
            for key in ('primary_material','primary_continuous','primary_stopping'):
                np.testing.assert_allclose(d[key],baseline[key],atol=1e-10,rtol=0)
        a=np.genfromtxt(folder/'conditional_probability_audit.csv',delimiter=',',names=True)
        assert len(a)>0
        assert min(a['retained_before_domain_conditioning'])>0
        assert max(a['dropped_mass'])<=1e-7+1e-15
        assert np.max(a['dropped_m2']-1e-7*a['m2_before_sparse'])<1e-12
        assert np.max(a['dropped_m4']-1e-7*a['m4_before_sparse'])<1e-10
        k=np.genfromtxt(folder/'secondary_kernel_audit.csv',delimiter=',',names=True)
        active=k['active']>0
        assert max(abs(k['angular_row_probability_min'][active]-1))<1e-12
        assert max(abs(k['angular_row_probability_max'][active]-1))<1e-12
    write(folder/'status.json',{'complete':True,'seconds':time.monotonic()-start,'pcg_audits':audits,'dose_sha256':digest(folder/'dose_components_audit.csv')})
    print('Finish '+label,flush=True)
    return folder


def main():
    validation=json.loads((OUT/'angle_probability_verification.json').read_text());assert validation['complete']
    regression=run('legacy_regression10',steps=10)
    a=np.genfromtxt(regression/'dose_components_audit.csv',delimiter=',',names=True)
    b=np.genfromtxt(ROOT/'three_bias_sources_checked/energy_ledger/coupled_no_transport_baseline/dose_components_audit.csv',delimiter=',',names=True)[:10]
    errors={k:float(abs(a[k]-b[k]).max()) for k in a.dtype.names}
    assert max(errors.values())<1e-10
    write(OUT/'legacy_regression.json',errors)
    # Existing optimized GPU PCG supports <=4096 angular nodes. Keep its
    # verified implementation unchanged: use 41/51/61 for transport controls;
    # independent source probability/moment checks still include 81 and finer.
    for n in (41,51,61):run(f'probability_n{n}',n,True)
    write(OUT/'controls_status.json',{'complete':True})


if __name__=='__main__':main()
