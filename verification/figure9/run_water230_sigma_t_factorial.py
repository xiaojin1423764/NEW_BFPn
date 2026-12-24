"""Full Water230 two-factor controls with the historical weak secondary source."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from run_water230_full_fine_t import ROOT, TABLE, checked_input, digest, verify, write
from run_water230_primary_sigma101 import ANCHOR, AUDIT, PATCH, RATE

PREVIOUS = ROOT/'build-water230-full-fine-t-20261215'
OUT = ROOT/'results/water230-sigma-t-factorial-20261217'
CASES = [('baseline', False, False), ('sigma_only', True, False),
         ('t_only', False, True), ('both', True, True)]


def build():
    OUT.mkdir(exist_ok=True)
    previous = json.loads((PREVIOUS/'old_T_control/run_manifest.json').read_text())
    for f,h in previous['source_sha256'].items():
        assert digest(PREVIOUS/'source'/f) == h, f
    src = OUT/'source'
    shutil.copytree(PREVIOUS/'source',src)
    file=src/'src/bfpm_solver.cu'
    code=file.read_text()
    point='    d_mu.copyFromHost(h_mu.data(), grid.Ng * 3);'
    for old,new in [(ANCHOR,ANCHOR+PATCH),(point,AUDIT+'\n'+point)]:
        assert code.count(old)==1
        code=code.replace(old,new)
    file.write_text(code)
    with (OUT/'build.log').open('w') as log:
        for command in (['cmake','-S',str(ROOT),'-B',str(OUT/'build'),f'-DSOURCE={src}',
                         '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                         '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                        ['cmake','--build',str(OUT/'build'),'--target','bfp_full_metric_solver','-j','6']):
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)


def run(base, hashes, angle, case, sigma, t_new, steps=2000):
    parent=OUT/f'angle{angle}'
    out=parent/(case if steps==2000 else f'{case}_smoke{steps}')
    if out.exists():
        status=out/'status.json'
        if status.is_file() and json.loads(status.read_text()).get('factorial_verified'):
            print(f'Already verified: {out.name}, {angle}x{angle}',flush=True)
            return
        raise RuntimeError(f'Incomplete run at {out}; archive it before relaunch')
    out.mkdir(parents=True)
    print(f'Starting {angle}x{angle}, {case}, {steps} steps',flush=True)
    cmd=base['command'].copy()
    cmd[0]=str(OUT/'build/bfp_full_metric_solver')
    for flag,val in [('--nmu',angle),('--nom',angle),('--time',steps*.02),('--output-dir',out)]:
        cmd[cmd.index(flag)+1]=str(val)
    opts={}
    inputs=dict(hashes)
    if t_new:
        cmd+=['--straggling-table',str(TABLE)]
        inputs[str(TABLE)]=digest(TABLE)
    if sigma:
        opts['BFPN_WATER230_PRIMARY_SIGMA101']=str(RATE)
        inputs[str(RATE)]=digest(RATE)
        meta=json.loads((RATE.parent.parent/'input_manifest.json').read_text())
        for path,sh in meta['raw_sha256'].items():
            assert digest(path)==sh
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(opts)
    here=dict(base,grid=dict(base['grid'],nmu=angle,nom=angle))
    write(out/'run_manifest.json',dict(command=cmd,inputs_sha256=inputs,environment=opts,grid=here['grid'],
            source_sha256=digest(OUT/'source/src/bfpm_solver.cu'),binary_sha256=digest(cmd[0]),
            new_primary_sigma=sigma,new_shared_t=t_new,scope='Original weak secondary source; no primary elastic jump'))
    start=time.monotonic()
    with (out/'run.log').open('w') as log:
        subprocess.run(['stdbuf','-oL',*cmd],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    verify(out,'new' if t_new else 'old',steps,here,time.monotonic()-start)
    p=cmd.index('--data')
    q=cmd.index('--secondary-data')
    original=np.loadtxt(Path(cmd[p+1])/'cross_total.txt')
    original_source=np.loadtxt(Path(cmd[q+1])/'cross_total.txt')
    got=np.genfromtxt(out/'sigma101_coefficients.csv',delimiter=',',names=True)
    np.testing.assert_array_equal(got['primary_loss'],np.loadtxt(RATE) if sigma else original)
    np.testing.assert_array_equal(got['secondary_loss'],original)
    np.testing.assert_array_equal(got['old_source'],original_source)
    status=json.loads((out/'status.json').read_text())
    status['output_sha256']['sigma101_coefficients.csv']=digest(out/'sigma101_coefficients.csv')
    status['factorial_verified']=True
    finished=out/'status_verified.tmp'
    write(finished,status)
    finished.replace(out/'status.json')
    print(f'Verified {angle}x{angle}, {case}: {status["elapsed_seconds"]:.1f} s',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true',help='reuse the isolated build and skip verified runs')
    args=parser.parse_args()
    base,hashes=checked_input()
    if args.resume:
        pid=OUT/'driver.pid'
        if pid.is_file() and (Path('/proc')/pid.read_text().strip()).exists():
            raise RuntimeError('The original driver is still running')
        assert (OUT/'build/bfp_full_metric_solver').is_file()
    else:
        build()
    run(base,hashes,11,'baseline',False,False,12)
    run(base,hashes,11,'both',True,True,12)
    for case,sigma,new in (CASES[1],CASES[3]):
        run(base,hashes,11,case,sigma,new)
    for case,sigma,new in CASES:
        run(base,hashes,21,case,sigma,new)


if __name__=='__main__':
    main()
