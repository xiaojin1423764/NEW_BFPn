#!/usr/bin/env python3
"""Build or run isolated Water230 primary energy/angle paired-event diagnostics."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from audit_water230_joint_elastic_baseline import ARCHIVE, ROOT, sha
from run_water230_sigma101_primary_refinement import patch as number_ledger_patch

PARENT=ARCHIVE/'angle21/full/run_manifest.json'
TABLE='BFPN_WATER230_ELASTIC_PAIRED'


def write(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')


def patch(text):
    def once(old,new):
        nonlocal text
        assert text.count(old)==1,old
        text=text.replace(old,new)
    once('#include "primary_elastic_jump.cuh"','#include "primary_elastic_jump.cuh"\n#include "primary_joint_elastic.cuh"')
    once('    const bool jump_enabled=std::getenv("BFPN_PRIMARY_ELASTIC_JUMP")!=nullptr;',f'''    const auto* paired_path=std::getenv("{TABLE}");
    const bool old_jump=std::getenv("BFPN_PRIMARY_ELASTIC_JUMP")!=nullptr;
    if(paired_path && (old_jump || !phys.primary_only || grid.Nmu!=grid.Nom ||
                       std::abs(grid.du-2./(grid.Nom+1))>1e-12 || std::abs(grid.dv-grid.du)>1e-12 ||
                       std::abs(phys.density-1.)>1e-12 || !phys.trapezoidal_yz))
        throw std::runtime_error("Paired events require the isolated uniform Water230 primary path");
    const bool jump_enabled=old_jump || paired_path;''')
    once('''        elastic_jump::apply(d_F.data(),d_f_F.data(),grid.Ng,nyz*n_angle,n_angle,
                            half_dt*.5,phys.density,stream_primary[0]);''',r'''        std::vector<double> paired;
        if(paired_path) {
            static primary_joint_elastic::Buffers table(paired_path,grid.Ng,grid.Nom,nyz*n_angle);
            paired=table.apply(d_F.data(),d_f_F.data(),half_dt*.5,grid.Ny,grid.Nz,
                               grid.du*grid.dv*grid.dy*grid.dz,stream_primary[0]);
        } else {
            elastic_jump::apply(d_F.data(),d_f_F.data(),grid.Ng,nyz*n_angle,n_angle,
                                half_dt*.5,phys.density,stream_primary[0]);
        }''')
    once('''        out<<std::setprecision(17)<<idx++<<','<<half_dt*.5<<','<<before[6]<<','<<after[6]''',r'''        if(paired_path) {
            static std::ofstream audit("primary_paired_elastic_ledger.csv");
            if(!idx)audit<<"call,cut_number,backward_number,angular_boundary_number,recoil_energy,cut_energy,backward_energy,angular_boundary_energy,number_residual,energy_residual\n";
            audit<<std::setprecision(17)<<idx;
            for(double v:paired)audit<<','<<v;
            const double nr=after[6]-before[6]+paired[0]+paired[1]+paired[2];
            const double er=after[0]-before[0]+paired[3]+paired[4]+paired[5]+paired[6];
            audit<<','<<nr<<','<<er<<'\n';
            if(!std::isfinite(nr) || !std::isfinite(er) || std::abs(nr)>2e-10 || std::abs(er)>5e-8)
                throw std::runtime_error("Primary paired-event current budget failed");
        }
        out<<std::setprecision(17)<<idx++<<','<<half_dt*.5<<','<<before[6]<<','<<after[6]''')
    return text


def build(work):
    parent=json.loads(PARENT.read_text())
    for name, checksum in parent['source_sha256'].items():
        assert sha(ARCHIVE/'source/src'/name)==checksum,name
    work.mkdir(parents=True,exist_ok=True)
    src=work/'source'
    shutil.copytree(ARCHIVE/'source',src)
    shutil.copy2(ROOT/'primary_joint_elastic.cuh',src/'src')
    cu=src/'src/bfpm_solver.cu'
    cu.write_text(patch(number_ledger_patch(cu.read_text())))
    with (work/'build.log').open('w') as f:
        for command in (['cmake','-S',str(ROOT),'-B',str(work/'build'),f'-DSOURCE={src}',
                         '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                         '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                        ['cmake','--build',str(work/'build'),'--target','bfp_full_metric_solver','-j','4']):
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT,check=True)


def run(work,table,steps,out):
    parent=json.loads(PARENT.read_text())
    src=table/'kernel.bin'
    kernel=json.loads((table/'kernel_manifest.json').read_text())
    assert sha(src)==kernel['kernel_sha256']
    assert kernel['max_number_adjoint_residual']<=1e-12 and kernel['max_energy_adjoint_residual']<=1e-10
    n=kernel['n']
    sigma=work/'analysis/primary_sigma101_cm_inverse.txt'
    assert sha(sigma)==parent['event_rate_sha256']
    for path,expected in parent['frozen_inputs_sha256'].items():
        assert sha(path)==expected,path
    cmd=parent['command'].copy()
    cmd[0]=str(work/'build/bfp_full_metric_solver')
    assert cmd[1]=='2000'
    for k,v in [('--nmu',n),('--nom',n),('--time',steps*.02),('--output-dir',out)]:
        cmd[cmd.index(k)+1]=str(v)
    cmd+=['--primary-only','--primary-dose-exclude-loss']
    options=dict(BFPN_WATER230_PRIMARY_SIGMA101=str(sigma),BFPN_PRIMARY_REFINEMENT='1',
                 BFPN_FULL_MODEL_CAPTURE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    options[TABLE]=str(src)
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(options)
    out.mkdir(parents=True,exist_ok=False)
    write(out/'run_manifest.json',dict(command=cmd,environment=options,steps=steps,angle=n,mode=kernel['mode'],
          binary_sha256=sha(cmd[0]),kernel=kernel,kernel_manifest_sha256=sha(table/'kernel_manifest.json'),
          sigma101_sha256=sha(sigma),parent_manifest_sha256=sha(PARENT)))
    start=time.monotonic()
    write(out/'status.json',dict(complete=False,status='running'))
    try:
        with (out/'run.log').open('w') as f:
            subprocess.run(['stdbuf','-oL',*cmd],env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        a=np.genfromtxt(out/'primary_paired_elastic_ledger.csv',delimiter=',',names=True,ndmin=1)
        assert len(a)==4*steps
        errors={k:float(np.max(np.abs(a[k]))) for k in ('number_residual','energy_residual')}
        assert errors['number_residual']<=2e-10 and errors['energy_residual']<=5e-8
        audit=[dict(v.split('=',1) for v in line.split()[1:]) for line in (out/'run.log').read_text().splitlines()
               if line.startswith('PCG_AUDIT ')]
        assert sorted(x['id'] for x in audit)==['0','1']
        for x in audit:
            assert x['grid']==f'{n}x{n}' and float(x['max_true_rel'])<=1e-9
            assert all(int(x[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
        d=np.loadtxt(out/'idd_output.txt',ndmin=2)
        assert d.shape==(steps,2) and np.isfinite(d).all()
        np.testing.assert_allclose(d[:,0],.02*np.arange(1,steps+1),rtol=0,atol=5e-12)
        write(out/'status.json',dict(complete=True,seconds=time.monotonic()-start,ledger_max=errors,pcg=audit))
    except BaseException:
        write(out/'status.json',dict(complete=False,status='failed',seconds=time.monotonic()-start))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--build',action='store_true')
    p.add_argument('--table',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--steps',type=int,default=2000)
    a=p.parse_args()
    if a.build: build(a.work.resolve())
    if a.table and a.output and 1<=a.steps<=2000:
        run(a.work.resolve(),a.table.resolve(),a.steps,a.output.resolve())
    elif a.table or a.output or not a.build:
        p.error('run requires --table and --output and steps in 1..2000')
