"""No-angle uniform 11/21 primary-only grid diagnostic for Water100/230."""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from run_dose_formula_matrix import OUT as TEMPLATE, command
from run_low_energy_stopping_audit import ROOT,digest,write

OUT=ROOT/'noangle_primary_grid'
BINARY=OUT/'build/bfp_full_metric_solver'


def run(case,angle):
    folder=OUT/f'{case}_angle{angle}_T_old_noangle_scored'
    folder.mkdir(parents=True,exist_ok=True)
    cmd=command(BINARY,case,angle,'old',folder,2000,noangle=True)
    for flag,value in [('--ny',1),('--nz',1),('--ly',.6),('--lz',.6)]:cmd[cmd.index(flag)+1]=str(value)
    cmd += ['--primary-only','--no-transport']
    if '--projected-source-weak-form' in cmd:cmd.remove('--projected-source-weak-form')
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')};env['OPENBLAS_NUM_THREADS']='1'
    inputs={}
    for flag in ['--stopping-table','--primary-straggling-scale-table']:
        if flag in cmd:inputs[cmd[cmd.index(flag)+1]]=digest(cmd[cmd.index(flag)+1])
    for flag in ['--data','--secondary-data']:
        for p in Path(cmd[cmd.index(flag)+1]).glob('*.txt'):inputs[str(p)]=digest(p)
    manifest=dict(case=case,angle=angle,T='old',uniform_grid=True,angle_step='disabled',
        scope='Primary only, no transverse transport; same energy grid/S/T as full-dose comparison.',
        command=cmd,binary_sha256=digest(BINARY),inputs_sha256=inputs,
        environment={'OPENBLAS_NUM_THREADS':'1','BFPN_*':'cleared'},
        grid=dict(nx=2000,ny=1,nz=1,ng=500,nmu=angle,nom=angle,dt=(40 if case=='water230' else 10)/2000))
    status=folder/'status.json'
    if status.exists() and json.loads(status.read_text()).get('complete'):
        assert json.loads((folder/'run_manifest.json').read_text())==manifest;return
    assert not (folder/'idd_output.txt').exists(),'Incomplete output needs a fresh folder'
    write(folder/'run_manifest.json',manifest);write(status,dict(complete=False))
    start=time.monotonic();print('Start',folder.name,flush=True)
    with (folder/'run.log').open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    s=np.genfromtxt(folder/'small_angle_dose.csv',delimiter=',',names=True)
    m=np.loadtxt(folder/'energy_moments.txt').reshape(2000,500,5)
    assert len(d)==len(s)==2000 and np.isfinite(m).all()
    assert all(np.isfinite(d[k]).all() for k in d.dtype.names)
    assert all(np.isfinite(s[k]).all() for k in s.dtype.names)
    audits=[line for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert not audits
    outputs=['idd_output.txt','dose_components_audit.csv','small_angle_dose.csv','energy_moments.txt']
    write(status,dict(complete=True,seconds=time.monotonic()-start,angular_solver_calls=0,
        outputs_sha256={name:digest(folder/name) for name in outputs}))
    print('Finish',folder.name,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for case in ['water230','water100']:
        for angle in [11,21]:run(case,angle)
    write(OUT/'status.json',dict(complete=True,runs=4,angle_step='off',T='old'))
