"""Compare primary P1 energy coefficients from new-bfpn and BFPn_GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, digest, write

OUT=ROOT/'cross_project_psi'
OLD=ROOT.parents[2]/'BFPn_GPU'
BASE=ROOT/'measured_T_repair/nominal'


def run(label,old=False,noangle=False,published_t=False,steps=2000):
    folder=OUT/label;folder.mkdir(parents=True,exist_ok=True)
    template=json.loads((BASE/'run_manifest.json').read_text())
    cmd=template['command'].copy()
    if old:cmd[0]=str(OLD/'build/bin/bfp_solver')
    cmd[1]=str(steps)
    for flag,value in [('--output-dir',folder),('--nmu',41),('--nom',41),
                       ('--time',steps*.02),('--lx',steps*.02)]:
        cmd[cmd.index(flag)+1]=str(value)
    # Secondary source projection is irrelevant for primary-only, and the
    # predecessor has no projected angular source representation.
    if '--projected-source-weak-form' in cmd:cmd.remove('--projected-source-weak-form')
    cmd+=['--save-energy-moments']
    if noangle:cmd+=['--no-angle']
    if published_t:
        cmd[cmd.index('--primary-straggling-scale-table')+1]=str(OLD/'results/primary_straggling_scale_fit_4case_fullctrl_hightolow_20260921/water/best_primary_straggling_scale.csv')
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',BFPN_ANGLE_MESH_ALPHA='0')
    if not old:env['BFPN_FULL_MODEL_CAPTURE']='1'
    inputs={cmd[cmd.index(flag)+1]:digest(cmd[cmd.index(flag)+1]) for flag in
            ['--stopping-table','--primary-straggling-scale-table']}
    data=Path(cmd[cmd.index('--data')+1])
    inputs.update({str(p):digest(p) for p in data.glob('*.txt')})
    manifest=dict(command=cmd,binary_sha256=digest(cmd[0]),inputs_sha256=inputs,
        environment={k:v for k,v in env.items() if k.startswith('BFPN_')},
        scope='Water230 primary-only; no transverse; uniform41; Ny=Nz=1; same S and sigma. '
              'P1 coefficients use the same 500 groups and basis.',
        old_energy_moments_correction=.25 if old else 1.,
        correction_reason='Old in-memory energyMomentKernel omits trapezoidal yz weights. '
                          'All four Ny=Nz=1 nodes are corners with weight1/4. This is an exact quadrature conversion, not fitted normalization.')
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        assert json.loads((folder/'run_manifest.json').read_text())==manifest
        return
    assert not (folder/'energy_moments.txt').exists(),'Incomplete run requires a new directory'
    write(folder/'run_manifest.json',manifest);write(folder/'status.json',dict(complete=False))
    start=time.monotonic();print('Start',label,flush=True)
    with (folder/'run.log').open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    a=np.loadtxt(folder/'energy_moments.txt').reshape(steps,500,5)
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a[:,:,2],np.broadcast_to(np.arange(500),(steps,500)))
    np.testing.assert_allclose(a[:,0,1],np.arange(1,steps+1)*.02,rtol=0,atol=1e-9)
    audits=[dict(v.split('=',1) for v in line.split() if '=' in v) for line in
            (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    for a in audits:
        assert float(a['max_true_rel'])<1e-9
        assert all(int(a[k])==0 for k in ['over_1e-9','significant_breakdown','significant_maxiter'])
    write(folder/'status.json',dict(complete=True,seconds=time.monotonic()-start,
        pcg_audits=audits,moments_sha256=digest(folder/'energy_moments.txt'),
        output_precision_note='Predecessor text diagnostics use default6 significant digits; comparison tolerance must account for rounding.'))
    print('Finish',label,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    if args.smoke:
        run('old_smoke10',old=True,steps=10)
        run('new_smoke10',steps=10)
    else:
        run('old_matched',old=True)
        run('new_matched')
        run('old_noangle',old=True,noangle=True)
        run('new_noangle',noangle=True)
        run('old_published_T',old=True,published_t=True)
