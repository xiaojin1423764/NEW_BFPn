#!/usr/bin/env python3
"""Replay the fixed Bone230 GPU configuration with a diagnostic omitted-source parent tap."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from fluka_reference import digest, write
from run_sphere import HERE, ROOT

ARCHIVE = HERE/'results/sigma101-mirror-dual-20261223-source-aware'
CONTROL = ARCHIVE/'bone230/gpu/radial/C/radial'
OUT = HERE/'results/bone230-dual-fixed-primary-gpu-omitted-source'
HEADER = HERE/'gpu_omitted_source_tap.cuh'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--resume-build', action='store_true', help='Reuse a failed build directory with no GPU output')
    args = p.parse_args()
    out = args.output.resolve()
    if args.resume_build:
        previous = json.loads((out/'status.json').read_text())
        if previous['state']!='failed' or any((out/'gpu_C').iterdir()):
            raise ValueError('Resume is only allowed for a failed build before GPU execution')
    else:
        out.mkdir(parents=True,exist_ok=False)
    source = out/'cuda/source'
    build = out/'cuda/build'
    folder = out/'gpu_C'
    folder.mkdir(exist_ok=args.resume_build)
    prior = json.loads((CONTROL/'run_manifest.json').read_text())
    if prior['status']!='complete' or digest(prior['command'][0])!=prior['binary_sha256']:
        raise RuntimeError('Archive binary differs')
    for path,sha in prior['inputs_sha256'].items():
        if digest(path)!=sha:
            raise RuntimeError(f'Original input differs: {path}')
    if not args.resume_build:
        shutil.copytree(ARCHIVE/'cuda/source',source)
    shutil.copyfile(HEADER,source/'src'/HEADER.name)
    kernel = source/'src/joint_birth_source.cuh'
    code = (ARCHIVE/'cuda/source/src/joint_birth_source.cuh').read_text()
    old = '        log<<std::setprecision(17)<<calls++'
    if code.count(old)!=1:
        raise ValueError('Unexpected archived source operator layout')
    code = code.replace('#pragma once','#pragma once\n#include "gpu_omitted_source_tap.cuh"',1)
    code = code.replace(old,'''        static omitted_source_tap::Tap tap(static_cast<int>(nn));
        tap.record({x.data(),rates.data(),lanes,na,ny,nz,measure*dg},dx,tally[5]+tally[7],calls,stream);
'''+old,1)
    kernel.write_text(code)
    binary = build/'bfp_full_metric_solver'
    cmd = [str(binary),*prior['command'][1:]]
    cmd[cmd.index('--output-dir')+1] = str(folder)
    env = {**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**prior['environment']}
    state = dict(state='building', command=cmd, gpu_archive=str(CONTROL),
                 diagnostic_patch_sha256=digest(HEADER), archived_joint_sha256=digest(ARCHIVE/'cuda/source/src/joint_birth_source.cuh'),
                 archived_solver_sha256=digest(ARCHIVE/'cuda/source/src/bfpm_solver.cu'))
    status = out/'status.json'
    write(status,state)
    try:
        with (out/'build.log').open('w') as f:
            for tool in (['cmake','-S',str(ROOT/'verification/figure9'),'-B',str(build),f'-DSOURCE={source}',
                          '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                          '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp -lineinfo'],
                         ['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','4']):
                subprocess.run(tool,stdout=f,stderr=subprocess.STDOUT,check=True)
        write(status,dict(state,state='gpu',binary_sha256=digest(binary)))
        with (folder/'run.log').open('w') as f:
            subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        write(status,dict(state,state='verifying'))
        for name in ('sphere_dose_primary_loss_once_planes.csv','sphere_dose_source_aware_planes.csv'):
            a,b=(np.loadtxt(p/name,delimiter=',',skiprows=1) for p in (CONTROL,folder))
            np.testing.assert_array_equal(a[:,:3],b[:,:3])
            np.testing.assert_allclose(a[:,3:],b[:,3:],atol=1e-10,rtol=2e-11,
                                       err_msg=f'Adding a read-only tap changed frozen dose: {name}')
        for name in ('joint_birth_ledger.csv','cn_energy_ledger.csv'):
            a,b=(np.loadtxt(p/name,delimiter=',',skiprows=1) for p in (CONTROL,folder))
            np.testing.assert_allclose(a,b,atol=2e-10,rtol=1e-11,err_msg=f'Changed {name}')
        p = folder/'omitted_source_parents.bin'
        with p.open('rb') as f:
            np.testing.assert_array_equal(np.fromfile(f,'<i4',4),[814203,2,128,500*169*16*16])
        if p.stat().st_size!=16+4000*(8+256*4):
            raise ValueError('Incomplete GPU parent samples')
        write(status,dict(state,state='complete',sample_sha256=digest(p),primary_and_forward_scores_verified=True))
    except Exception as exc:
        write(status,dict(state,state='failed',error=repr(exc)))
        raise


if __name__=='__main__':
    main()
