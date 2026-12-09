"""Actual old DST versus current PCG on identical inputs and five-point PDE.
Also check both flat stencils against independent SciPy DST/direct solves.
"""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.fft import dstn, idstn
from scipy.sparse import diags, kron
from scipy.sparse.linalg import splu

from run_angle_solver_bridge import OUT, OLD
from run_low_energy_stopping_audit import ROOT, digest, write

HARNESS = r'''
#include "../source/src/angle_diffusion.cu"
#define AngleDiffusionSolver PredecessorAngleDiffusionSolver
#include "OLD_ANGLE_PATH"
#undef AngleDiffusionSolver
#include <fstream>
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void save(const std::string& s,const std::vector<double>& v){std::ofstream f(s,std::ios::binary);f.write((char*)v.data(),v.size()*sizeof(double));if(!f)throw std::runtime_error("write failed");}
int main(int argc,char** argv){
 if(argc!=2)return 2;int n=std::atoi(argv[1]),m=n*n,ng=5,nyz=3;
 double du=1.6/(n+1),dv=2.0/(n+1),dt=.02,rho=1.757;
 std::vector<double> sigma{.000069,.001,.02,.4,1.},input(ng*nyz*m),actual(input.size()),old(input.size());
 for(int g=0;g<ng;++g)for(int p=0;p<nyz;++p)for(int a=0;a<m;++a){
  double u=-.8+(a%n+1)*du,v=-1.+(a/n+1)*dv;
  input[(g*nyz+p)*m+a]=p==0?(a==m/2?1./(du*dv):0.):(p==1?exp(-70*(u*u+v*v)):sin(.13*a+.17*g)-.2*cos(.05*a));
 }
 double *state,*sig;ck(cudaMalloc(&state,input.size()*8));ck(cudaMalloc(&sig,ng*8));
 ck(cudaMemcpy(sig,sigma.data(),ng*8,cudaMemcpyHostToDevice));
 AngleDiffusionSolver pcg(n,n,nullptr);pcg.setPcgParameters(1000,1e-12);
 pcg.initializeDiffusionFactor(sig,du,dv,dt,rho);
 PredecessorAngleDiffusionSolver dst(n,n,nullptr);dst.initializeDiffusionFactor(sig,du,dv,dt,rho);
 for(int steps: {1,25}){
  ck(cudaMemcpy(state,input.data(),input.size()*8,cudaMemcpyHostToDevice));
  for(int i=0;i<steps;++i)pcg.solveEq19(state,sig,nyz,ng,dt,rho);
  ck(cudaDeviceSynchronize());ck(cudaMemcpy(actual.data(),state,actual.size()*8,cudaMemcpyDeviceToHost));
  save("pcg_"+std::to_string(steps)+".bin",actual);
  ck(cudaMemcpy(state,input.data(),input.size()*8,cudaMemcpyHostToDevice));
  for(int i=0;i<steps;++i)dst.solveEq19(state,sig,nyz,ng,dt,rho);
  ck(cudaDeviceSynchronize());ck(cudaMemcpy(old.data(),state,old.size()*8,cudaMemcpyDeviceToHost));
  save("dst_"+std::to_string(steps)+".bin",old);
 }
 save("input.bin",input);save("sigma.bin",sigma);ck(cudaFree(state));ck(cudaFree(sig));
}
'''


def main():
    folder=OUT/'kernel_validation';folder.mkdir(exist_ok=True)
    harness=folder/'bridge_kernel.cu'
    harness.write_text(HARNESS.replace('OLD_ANGLE_PATH',str(OLD/'src/angle_diffusion.cu')))
    nvidia=ROOT/'venv/lib/python3.12/site-packages/nvidia'
    lib=next((nvidia/'cufft/lib').glob('libcufft.so.*'))
    cmd=['/usr/local/cuda/bin/nvcc','-O2','-std=c++17','-arch=sm_120',
         '-I'+str(nvidia/'cublas/include'),'-I'+str(nvidia/'cufft/include'),'-I'+str(nvidia/'cusparse/include'),
         str(harness),'-L'+str(lib.parent),'-l:'+lib.name,'-Xlinker','-rpath','-Xlinker',str(lib.parent),'-o',str(folder/'bridge_kernel')]
    with (folder/'build.log').open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    report=[]
    for mode in ['flat_fd','flat_q1']:
        for n in [11,21,41]:
            run=folder/f'{mode}_{n}';run.mkdir(exist_ok=True)
            env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
            env['BFPN_BRIDGE_ANGLE']=mode
            with (run/'run.log').open('w') as log:
                subprocess.run([str(folder/'bridge_kernel'),str(n)],cwd=run,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            x=np.fromfile(run/'input.bin').reshape(5,3,n,n)
            sigma=np.fromfile(run/'sigma.bin')
            du=1.6/(n+1);dv=2/(n+1)
            k=np.arange(1,n+1)
            eig=(2-2*np.cos(np.pi*k/(n+1)))/du**2
            eigv=(2-2*np.cos(np.pi*k/(n+1)))/dv**2
            lam=eig[None,:]+eigv[:,None]
            factors=(1-.25*.02*1.757*sigma[:,None,None]*lam)/(1+.25*.02*1.757*sigma[:,None,None]*lam)
            # Independent tensor-product flat Q1 stiffness and lumped area mass.
            def km(h):
                return (diags([-np.ones(n-1),2*np.ones(n),-np.ones(n-1)],[-1,0,1])/h,
                        diags([np.ones(n-1),4*np.ones(n),np.ones(n-1)],[-1,0,1])*h/6)
            ku,mu=km(du);kv,mv=km(dv)
            d=-(kron(kv,mu)+kron(mv,ku)).tocsc()/(du*dv)
            eye=diags(np.ones(n*n),format='csc')
            for steps in [1,25]:
                dst_ref=idstn(dstn(x,type=1,axes=(-2,-1))*factors[:,None]**steps,type=1,axes=(-2,-1))
                old=np.fromfile(run/f'dst_{steps}.bin').reshape(x.shape)
                actual=np.fromfile(run/f'pcg_{steps}.bin').reshape(x.shape)
                ref=dst_ref.copy()
                if mode=='flat_q1':
                    for g in range(5):
                        kap=.25*.02*1.757*sigma[g]
                        a=splu(eye-kap*d);b=eye+kap*d
                        y=x[g].reshape(3,n*n).T.copy()
                        for i in range(steps):y=a.solve(b@y)
                        ref[g]=y.T.reshape(3,n,n)
                def rel(a,b):return float(np.linalg.norm((a-b).ravel())/np.linalg.norm(b.ravel()))
                row=dict(mode=mode,n=n,steps=steps,old_vs_independent_dst_relL2=rel(old,dst_ref),
                         pcg_vs_independent_relL2=rel(actual,ref),pcg_vs_old_relL2=rel(actual,old),
                         pcg_vs_independent_max_abs=float(abs(actual-ref).max()))
                assert row['old_vs_independent_dst_relL2']<1e-12,row
                assert row['pcg_vs_independent_relL2']<1e-9,row
                if mode=='flat_fd':assert row['pcg_vs_old_relL2']<1e-9,row
                report.append(row);print(row,flush=True)
    write(folder/'validation.json',dict(complete=True,rows=report,
        binary_sha256=digest(folder/'bridge_kernel'),old_source_sha256=digest(OLD/'src/angle_diffusion.cu'),
        input_scope='5 energies x 3 planes: delta, smooth Gaussian, signed oscillatory; anisotropic du/dv; rho=1.757',
        reference='SciPy analytic DST-I for FD; independently assembled tensor Q1 and SciPy sparse LU for flat Q1'))


if __name__=='__main__':main()
