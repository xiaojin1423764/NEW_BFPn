#!/usr/bin/env python3
"""Replay the immutable archive, retaining secondary reaction moments by AB slab and energy."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from audit_bone230_core_implementation import HERE, RESULTS, RUN, digest
from fluka_reference import write

OUT=RESULTS/'bone230-dual-secondary-reaction-replacement'
HEADER=HERE/'gpu_secondary_reaction_moments.cuh'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT/'replay')
    out=p.parse_args().output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    status=out/'status.json'
    try:
        previous=json.loads((RUN/'run_manifest.json').read_text())
        assert previous['status']=='complete' and digest(previous['command'][0])==previous['binary_sha256']
        assert '--trapezoidal-yz' in previous['command']
        assert all(digest(path)==checksum for path,checksum in previous['inputs_sha256'].items())
        source,build=out/'cuda/source',out/'cuda/build'
        archive=Path(previous['command'][0]).parents[1]/'source'
        shutil.copytree(archive,source)
        shutil.copyfile(HEADER,source/'src'/HEADER.name)
        solver=source/'src/bfpm_solver.cu'
        text=solver.read_text()
        hook='void BFPnSolver::saveSphereDose(double depth) {'
        assert text.count(hook)==1
        solver.write_text(text.replace(hook, f'''#include "{HEADER.name}"
{hook}
    if (!phys.primary_only) {{
        static secondary_reaction_tap::Tap tap(grid.Ng,grid.Ny);
        tap.save(d_F1.data(),d_f_F1.data(),grid.Ng,grid.Ny,grid.Nz,
                 grid.Nmu*grid.Nom,grid.du*grid.dv*grid.dy*grid.dz,depth);
    }}'''))
        binary=build/'bfp_full_metric_solver'
        folder=out/'gpu_C'
        folder.mkdir()
        command=[str(binary),*previous['command'][1:]]
        command[command.index('--output-dir')+1]=str(folder)
        state=dict(command=command,archive=str(RUN),tap_sha256=digest(HEADER),
                   archived_solver_sha256=digest(archive/'src/bfpm_solver.cu'))
        write(status,dict(state,state='building'))
        with (out/'build.log').open('w') as log:
            for cmd in (['cmake','-S',str(HERE.parent/'figure9'),'-B',str(build),f'-DSOURCE={source}',
                         '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                         '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp -lineinfo'],
                        ['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','4']):
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        state['binary_sha256']=digest(binary)
        write(status,dict(state,state='gpu'))
        with (folder/'run.log').open('w') as log:
            env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**previous['environment']}
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        write(status,dict(state,state='verifying'))
        for name in ('sphere_dose_primary_loss_once_planes.csv','sphere_dose_source_aware_planes.csv',
                     'cn_energy_ledger.csv','joint_birth_ledger.csv'):
            a,b=[np.loadtxt(base/name,delimiter=',',skiprows=1) for base in (RUN,folder)]
            np.testing.assert_allclose(a,b,rtol=2e-11,atol=1e-10,err_msg=name)
        path=folder/'secondary_reaction_moments.bin'
        assert path.stat().st_size==16+2000*(8+2*8*500*16)
        with path.open('rb') as file:
            np.testing.assert_array_equal(np.fromfile(file,'<i4',4),[912101,1,500,16])
        write(status,dict(state,state='complete',moment_sha256=digest(path),primary_and_secondary_scores_verified=True))
    except Exception as e:
        write(status,dict(state='failed',error=repr(e)))
        raise


if __name__=='__main__':
    main()
