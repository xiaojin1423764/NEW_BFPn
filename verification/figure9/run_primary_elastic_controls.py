"""Isolated PCG primary elastic-energy controls; never overwrite baselines."""
import json, os, subprocess, time
import numpy as np
from run_low_energy_stopping_audit import ROOT, write, digest
OUT=ROOT/'primary_elastic_jump_audit'
BASE=ROOT/'water230_nonuniform_primary_verified/n41_alpha3'
EVENT=ROOT/'consistent_source_primary_audit/primary_event_sigma'

def run(label, quantiles=None, event=False, steps=2000, short=False):
    folder=OUT/label
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        return folder
    folder.mkdir(exist_ok=True)
    t=json.loads((BASE/'run_manifest.json').read_text()); cmd=t['command'].copy()
    cmd[0]=str(OUT/'build/bfp_full_metric_solver');cmd[1]=str(steps)
    for flag,val in [('--output-dir',folder),('--time',.2 if short else 40),('--lx',.2 if short else 40)]:
        cmd[cmd.index(flag)+1]=str(val)
    if event:cmd[cmd.index('--data')+1]=str(EVENT/'input')
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',BFPN_ANGLE_MESH_ALPHA='3',BFPN_FULL_MODEL_CAPTURE='1')
    if quantiles:env['BFPN_PRIMARY_ELASTIC_JUMP']=str(OUT/f'kernel/elastic_jump_{quantiles}.txt')
    write(folder/'run_manifest.json',{'command':cmd,'environment':{k:v for k,v in env.items() if k.startswith('BFPN_')},'binary_sha256':digest(cmd[0]),'elastic_table_sha256':digest(env['BFPN_PRIMARY_ELASTIC_JUMP']) if quantiles else None,'scope':'Primary-only, no transverse; nonuniform41 alpha3 PCG; elastic energy-only, unchanged angular diffusion and continuous dose score.'})
    write(folder/'status.json',{'complete':False});start=time.monotonic();print('Start',label,flush=True)
    with (folder/'run.log').open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(d)==steps and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    m=np.memmap(folder/'primary_moments.bin',dtype='float64',mode='r',shape=(steps,500,8));assert np.isfinite(m).all()
    audits=[dict(v.split('=',1) for v in line.split() if '=' in v) for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for a in audits:
        assert float(a['max_true_rel'])<1e-9
        assert all(int(a[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
    regression=None
    if short:
        b=np.genfromtxt(BASE/'dose_components_audit.csv',delimiter=',',names=True)
        regression=max(float(abs(d[k]-b[k][:steps]).max()) for k in d.dtype.names)
        assert regression<1e-10
    write(folder/'status.json',{'complete':True,'seconds':time.monotonic()-start,'pcg_audits':audits,'off_regression_max_absolute':regression})
    print('Finish',label,flush=True);return folder

if __name__=='__main__':
    assert json.loads((OUT/'verification/summary.json').read_text())['complete']
    run('off_regression',steps=10,short=True)
    run('original_sigma_jump64',64)
    run('event_sigma_jump64',64,True)
    run('event_sigma_jump32',32,True)
    run('event_sigma_jump128',128,True)
    run('event_sigma_jump64_dt_half',64,True,4000)
    run('event_sigma_jump64_dt_quarter',64,True,8000)
