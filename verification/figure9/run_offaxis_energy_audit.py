"""Fixed-angle energy evolution must equal axial evolution at s=sqrt(q)*x.

Patch only the initial beam in an isolated source. Keep all transport/score
operators verbatim; original T. Normalize physical current at the chosen angle.
"""
import difflib
import json
import os
import shutil
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, digest, write

OUT=ROOT/'offaxis_energy_audit'
BASE=ROOT/'angle_solver_bridge'


def prepare():
    OUT.mkdir(exist_ok=True)
    source=OUT/'source'
    if not source.exists():shutil.copytree(BASE/'source',source)
    original=(BASE/'source/src/bfpm_solver.cu').read_text()
    text=original
    anchor='    d_F.copyFromHost(h_F.data(), nyz * grid.Ng * n_angle);'
    assert text.count(anchor)==1
    insert=r'''
    // Diagnostic mono-directional beam; no change to any evolution operator.
    if(const char* target_env=std::getenv("BFPN_OFFAXIS_NODE")) {
        if(!phys.discrete_angle_delta || !phys.no_angle || !phys.no_transport ||
           grid.Nmu%2!=1 || grid.Nom%2!=1)
            throw std::runtime_error("Off-axis audit requires odd grids, delta, no angle/transport");
        const int target=std::stoi(target_env);
        if(target<0 || target>=n_angle)throw std::runtime_error("Invalid off-axis node");
        const int center=(grid.Nmu/2)*grid.Nom+grid.Nom/2;
        const double q=projectedQ(target,grid.Nom,grid.Nmu,grid.du,grid.dv);
        const double amplitude=q*std::sqrt(q); // Preserve J=q^-3/2 psi, not raw coordinate mass.
        for(size_t p=0;p<nyz*grid.Ng;++p){
            const size_t start=p*n_angle;
            const double a=h_F[start+center],b=h_f_F[start+center];
            for(int j=0;j<n_angle;++j){h_F[start+j]=0.;h_f_F[start+j]=0.;}
            h_F[start+target]=amplitude*a;
            h_f_F[start+target]=amplitude*b;
        }
        std::cout<<"OFFAXIS_INITIAL node="<<target<<" q="<<std::setprecision(17)<<q
                 <<" sqrtq="<<std::sqrt(q)<<" J_preserved=true\n";
    }
'''
    text=text.replace(anchor,insert+'\n'+anchor)
    dest=source/'src/bfpm_solver.cu'
    if dest.read_text()!=text:dest.write_text(text)
    (OUT/'initial_beam_only.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(True),text.splitlines(True),fromfile='bridge/bfpm_solver.cu',tofile='offaxis/bfpm_solver.cu')))
    binary=OUT/'build/bfp_full_metric_solver'
    with (OUT/'build.log').open('w') as f:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(OUT/'build'),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],stdout=f,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(OUT/'build'),'--target','bfp_full_metric_solver','-j','2'],
            stdout=f,stderr=subprocess.STDOUT,check=True)
    return binary


def run(binary,energy,node,axial_reference=False,cache=True):
    n=11;h=2/(n+1);u=(node%n-n//2)*h;v=(node//n-n//2)*h
    c=float(np.sqrt(1+u*u+v*v))
    nsteps=round(2000*c) if axial_reference else 2000
    length=nsteps*.02
    label=f'water{energy}_node{node}_'+('axial_path' if axial_reference else 'offaxis')+'_dx002'+('' if cache else '_uncached')
    folder=OUT/label;folder.mkdir(exist_ok=True)
    base=json.loads((BASE/'full_full_energy/run_manifest.json').read_text())
    cmd=base['command'].copy();cmd[0]=str(binary)
    length=(40 if energy==230 else 10)*(c if axial_reference else 1)
    nsteps=round(length/.02)
    length=nsteps*.02
    cmd[1]=str(nsteps)
    for flag,value in [('--nmu',n),('--nom',n),('--time',length),('--lx',length),
                       ('--energy',energy),('--output-dir',folder)]:
        cmd[cmd.index(flag)+1]=str(value)
    cmd+=['--no-angle','--discrete-angle-delta']
    if not cache:cmd.remove('--cache-strict-energy-factors')
    assert '--primary-straggling-scale-table' not in cmd
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',BFPN_OFFAXIS_NODE=str(n*n//2 if axial_reference else node))
    manifest=dict(command=cmd,binary_sha256=digest(binary),patch_sha256=digest(OUT/'initial_beam_only.patch'),
        environment={k:v for k,v in env.items() if k.startswith('BFPN_')},energy=energy,
        node=node,u=u,v=v,sqrtq=c,axial_reference=axial_reference,cache=cache,T='original',
        steps=nsteps,ng=500,n=n,dx_cm=.02,length_cm=length,
        inputs_sha256={p:digest(p) for p in base['inputs_sha256']})
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        assert json.loads((folder/'run_manifest.json').read_text())==manifest
        return
    assert not (folder/'primary_moments.bin').exists(),'Incomplete output; use a new directory'
    write(folder/'run_manifest.json',manifest);write(folder/'status.json',dict(complete=False))
    start=time.monotonic();print('Start',label,flush=True)
    with (folder/'run.log').open('w') as f:
        subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    p=np.fromfile(folder/'primary_moments.bin').reshape(nsteps,500,10)
    assert np.isfinite(p).all()
    q=1 if axial_reference else c*c
    # A single direction stays fixed for every energy/depth, including signed tails.
    np.testing.assert_allclose(p[:,:,8:10],q**1.5*p[:,:,:2],rtol=1e-13,atol=1e-28)
    np.testing.assert_allclose(p[:,:,2:4],q**.5*p[:,:,:2],rtol=1e-13,atol=1e-28)
    np.testing.assert_allclose(p[:,:,4:6],(q-1)*p[:,:,:2],rtol=1e-13,atol=1e-28)
    write(folder/'status.json',dict(complete=True,seconds=time.monotonic()-start,
        outputs_sha256={p.name:digest(p) for p in folder.iterdir() if p.suffix=='.bin' or p.name=='dose_components_audit.csv'}))
    print('Finish',label,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    binary=prepare()
    for energy in [230,100]:
        for node in [63,97]: # (u,v)=(.5,0),(.6667,.5) on uniform11
            run(binary,energy,node)
            run(binary,energy,node,axial_reference=True)
    run(binary,230,97,cache=False)
    run(binary,230,60)
    write(OUT/'status.json',dict(complete=True,runs=10,T='original'))
