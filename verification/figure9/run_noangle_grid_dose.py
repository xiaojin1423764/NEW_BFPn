"""Uniform 11/21 angle grids with the angular diffusion step disabled."""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from run_dose_formula_matrix import OUT as TEMPLATE, command
from run_low_energy_stopping_audit import ROOT, digest, write

OUT=ROOT/'noangle_grid_dose'
BINARY=TEMPLATE/'build/bfp_full_metric_solver'


def run(case,angle):
    folder=OUT/f'{case}_angle{angle}_T_old_noangle'
    folder.mkdir(parents=True,exist_ok=True)
    binary=BINARY
    cmd=command(binary,case,angle,'old',folder,2000,noangle=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env['OPENBLAS_NUM_THREADS']='1'
    inputs={}
    for flag in ['--stopping-table','--primary-straggling-scale-table']:
        if flag in cmd:inputs[cmd[cmd.index(flag)+1]]=digest(cmd[cmd.index(flag)+1])
    for flag in ['--data','--secondary-data']:
        for p in Path(cmd[cmd.index(flag)+1]).glob('*.txt'):inputs[str(p)]=digest(p)
    manifest=dict(case=case,angle=angle,T='old',angular_step='disabled by --no-angle',
        uniform_angular_grid=True,command=cmd,binary_sha256=digest(binary),inputs_sha256=inputs,
        environment={'OPENBLAS_NUM_THREADS':'1','BFPN_*':'cleared'},
        grid=dict(nx=2000,ny=14,nz=14,ng=500,nmu=angle,nom=angle,dt=(40 if case=='water230' else 10)/2000),
        dose_formulas=['full angular dose','small-angle q=1 paired score'],
        scope='Same configuration as dose_formula_matrix_water; primary+secondary, old T; full and q=1 score only for diagnostics.')
    status_path=folder/'status.json'
    if status_path.exists() and json.loads(status_path.read_text()).get('complete'):
        assert json.loads((folder/'run_manifest.json').read_text())==manifest
        return
    assert not (folder/'dose_components_audit.csv').exists(),'Incomplete output requires new directory'
    write(folder/'run_manifest.json',manifest);write(status_path,dict(complete=False))
    start=time.monotonic();print('Start',folder.name,flush=True)
    with (folder/'run.log').open('w') as f:
        subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    s=np.genfromtxt(folder/'small_angle_dose.csv',delimiter=',',names=True)
    m=np.loadtxt(folder/'energy_moments.txt').reshape(2000,500,5)
    assert len(d)==len(s)==2000 and np.isfinite(m).all()
    assert all(np.isfinite(d[k]).all() for k in d.dtype.names)
    assert all(np.isfinite(s[k]).all() for k in s.dtype.names)
    np.testing.assert_array_equal(d['depth_cm'],s['depth_cm'])
    np.testing.assert_allclose(s['primary_eq108']+s['secondary_eq109'],s['total_eq108_109'],atol=1e-11,rtol=0)
    audits=[dict(x.split('=',1) for x in line.split() if '=' in x) for line in
        (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert not audits,'--no-angle should skip the angular PCG solves'
    outputs=[folder/name for name in ['dose_components_audit.csv','small_angle_dose.csv','energy_moments.txt']]
    write(status_path,dict(complete=True,seconds=time.monotonic()-start,
        outputs_sha256={p.name:digest(p) for p in outputs},angular_solver_calls=0))
    print('Finish',folder.name,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    assert BINARY.exists()
    OUT.mkdir(exist_ok=True)
    for case in ['water230','water100']:
        for angle in [11,21]:run(case,angle)
    write(OUT/'status.json',dict(complete=True,full_runs=4,T='old',uniform=True,angle_step='off'))
