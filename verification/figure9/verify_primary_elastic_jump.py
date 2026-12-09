"""GPU jump vs independent SciPy sparse generator and exponential solution."""
import json
import os
import subprocess

import numpy as np
from scipy.sparse import load_npz
from scipy.sparse.linalg import expm_multiply

from score_elastic_primary_continuation import OUT
from run_low_energy_stopping_audit import ROOT,write

HARNESS=r'''
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#define CUDA_CHECK(x) do{auto e=(x);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}while(0)
__device__ double projectedSqrtQ(int a){return sqrt(1.+.01*a);}
#include "primary_elastic_jump.cuh"
int main(int argc,char**argv){
 const int ng=500,lanes=5,N=ng*lanes;
 double* F;double* f;CUDA_CHECK(cudaMalloc(&F,N*8));CUDA_CHECK(cudaMalloc(&f,N*8));
 std::vector<double>a(N),b(N);
 for(int g=0;g<ng;++g)for(int l=0;l<lanes;++l){
    a[g*lanes+l]=exp(-.5*pow((g-150.-35*l)/20.,2));
    b[g*lanes+l]=.12*a[g*lanes+l]*sin(.03*g+l);
 }
 const int steps=std::atoi(argv[1]);const double dt=1./steps;
 CUDA_CHECK(cudaMemcpy(F,a.data(),N*8,cudaMemcpyHostToDevice));
 CUDA_CHECK(cudaMemcpy(f,b.data(),N*8,cudaMemcpyHostToDevice));
 for(int j=0;j<steps;++j)elastic_jump::apply(F,f,ng,lanes,lanes,dt,1.,0);
 CUDA_CHECK(cudaDeviceSynchronize());
 CUDA_CHECK(cudaMemcpy(a.data(),F,N*8,cudaMemcpyDeviceToHost));
 CUDA_CHECK(cudaMemcpy(b.data(),f,N*8,cudaMemcpyDeviceToHost));
 FILE*fp=fopen(argv[2],"wb");fwrite(a.data(),8,N,fp);fwrite(b.data(),8,N,fp);fclose(fp);
 CUDA_CHECK(cudaFree(F));CUDA_CHECK(cudaFree(f));
}
'''


def main():
    folder=OUT/'verification';folder.mkdir(exist_ok=True)
    (folder/'jump.cu').write_text(HARNESS)
    with (folder/'build.log').open('w') as log:
        subprocess.run(['/usr/local/cuda/bin/nvcc','-O2','-std=c++17','-arch=sm_120','-I'+str(ROOT),str(folder/'jump.cu'),'-o',str(folder/'jump')],stdout=log,stderr=subprocess.STDOUT,check=True)
    G=load_npz(OUT/'kernel/elastic_generator_64.npz')
    g=np.arange(500)[:,None];l=np.arange(5)[None,:]
    F=np.exp(-.5*((g-150-35*l)/20)**2);f=.12*F*np.sin(.03*g+l)
    initial=np.empty((1000,5));initial[::2]=F;initial[1::2]=f
    errors=[];rows=[]
    for steps in (10,20,40):
        result=folder/f'gpu_{steps}.bin'
        env=os.environ.copy();env['BFPN_PRIMARY_ELASTIC_JUMP']=str(OUT/'kernel/elastic_jump_64.txt')
        with (folder/f'run_{steps}.log').open('w') as log:
            subprocess.run([str(folder/'jump'),str(steps),str(result)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        raw=np.fromfile(result).reshape(2,500,5)
        gpu=np.empty((1000,5));gpu[::2]=raw[0];gpu[1::2]=raw[1]
        cpu=initial.copy();exact=np.empty_like(cpu)
        scale=np.sqrt(1+.01*np.arange(5));dt=1/steps
        for _ in range(steps):
            y=cpu+dt*(G@cpu)*scale
            cpu=.5*cpu+.5*(y+dt*(G@y)*scale)
        for lane in range(5):exact[:,lane]=expm_multiply(G*scale[lane],initial[:,lane])
        np.testing.assert_allclose(gpu,cpu,rtol=1e-12,atol=3e-14)
        error=float(np.linalg.norm(gpu-exact)/np.linalg.norm(exact));errors.append(error)
        rows.append({'steps':steps,'gpu_cpu_max_absolute':float(abs(gpu-cpu).max()),'relative_error_vs_exponential':error})
    assert errors[0]/errors[1]>3.8 and errors[1]/errors[2]>3.8
    write(folder/'summary.json',{'complete':True,'solves':rows,
          'scope':'Sparse empirical P1 elastic energy generator, signed slopes, five distinct sqrt(q) values; GPU SSPRK2 equals independent sparse CPU update and converges second-order to matrix exponential. Does not establish positivity of all P1 endpoint values or physical adequacy of energy-only jumps.'})
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
