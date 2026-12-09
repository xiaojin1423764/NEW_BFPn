"""Independent sparse-direct verification of extended angle PCG on 61x61."""
import json
import subprocess

import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve

from run_angle_peak_resolution import OUT
from run_low_energy_stopping_audit import ROOT,write

HARNESS=r'''
#include "source/src/angle_diffusion.cu"
#include <fstream>
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void save(const char* name,const std::vector<double>& v){std::ofstream f(name,std::ios::binary);f.write((char*)v.data(),v.size()*sizeof(double));}
int main(){
 const int n=61,m=n*n,ng=5,nyz=3;double h=2./(n+1);
 auto geo=assembleFullMetricAngularGeometry(n,n,h,h);
 std::vector<double> sigma{.000069,.001,.02,.4,1.},input(ng*nyz*m),output(input.size());
 for(int g=0;g<ng;++g)for(int p=0;p<nyz;++p)for(int a=0;a<m;++a){
  double u=-1.+(a%n+1)*h,v=-1.+(a/n+1)*h;
  input[(g*nyz+p)*m+a]=p==0?(a==m/2?1./(h*h):0.):(p==1?exp(-100.*(u*u+v*v)):sin(.13*a));
 }
 double *state,*sig;ck(cudaMalloc(&state,input.size()*8));ck(cudaMalloc(&sig,ng*8));
 ck(cudaMemcpy(state,input.data(),input.size()*8,cudaMemcpyHostToDevice));ck(cudaMemcpy(sig,sigma.data(),ng*8,cudaMemcpyHostToDevice));
 AngleDiffusionSolver solver(n,n,nullptr);solver.setPcgParameters(1000,1e-11);
 solver.initializeDiffusionFactor(sig,h,h,.02,1.);solver.solveEq19(state,sig,nyz,ng,.02,1.);ck(cudaDeviceSynchronize());
 ck(cudaMemcpy(output.data(),state,output.size()*8,cudaMemcpyDeviceToHost));
 save("input.bin",input);save("output.bin",output);save("stencil.bin",geo.dg_stencil);save("sqrtq.bin",geo.sqrt_q);save("weight.bin",geo.weight);save("sigma.bin",sigma);
 ck(cudaFree(state));ck(cudaFree(sig));
}
'''


def main(n=61):
    folder=OUT/('kernel_validation' if n==61 else f'kernel_validation_n{n}');folder.mkdir(exist_ok=True)
    harness=folder/'verify_kernel.cu'
    harness.write_text(HARNESS.replace('#include \"source/src/angle_diffusion.cu\"','#include \"../source/src/angle_diffusion.cu\"').replace('const int n=61,',f'const int n={n},'))
    include=ROOT/'venv/lib/python3.12/site-packages/nvidia/cublas/include'
    with (folder/'build.log').open('w') as log:
        subprocess.run(['/usr/local/cuda/bin/nvcc','-O2','-std=c++17','-arch=sm_120',f'-I{include}',
            str(harness),'-o',str(folder/'verify_kernel')],stdout=log,stderr=subprocess.STDOUT,check=True)
    with (folder/'run.log').open('w') as log:
        subprocess.run([str(folder/'verify_kernel')],cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True)
    m=n*n
    stencil=np.fromfile(folder/'stencil.bin').reshape(m,9);q=np.fromfile(folder/'sqrtq.bin');w=np.fromfile(folder/'weight.bin')
    row=[];col=[];val=[]
    for a in range(m):
        j,i=divmod(a,n)
        for dj in (-1,0,1):
            for di in (-1,0,1):
                if 0<=j+dj<n and 0<=i+di<n:
                    row.append(a);col.append(a+dj*n+di);val.append(stencil[a,(dj+1)*3+di+1])
    D=coo_matrix((val,(row,col)),shape=(m,m)).tocsc()
    old=np.fromfile(folder/'input.bin').reshape(5,3,m);new=np.fromfile(folder/'output.bin').reshape(5,3,m)
    sigma=np.fromfile(folder/'sigma.bin');checks=[]
    for g,s in enumerate(sigma):
        A=diags(w)-.005*s*D;B=diags(w)+.005*s*D;rhs=B@(old[g]*q).T
        ref=spsolve(A,rhs);actual=(new[g]*q).T
        relative=float(np.linalg.norm(actual-ref)/np.linalg.norm(ref))
        residual=float(np.linalg.norm(A@actual-rhs)/np.linalg.norm(rhs))
        assert relative<1e-8 and residual<1e-9,(relative,residual)
        checks.append({'sigma':float(s),'relative_solution_error':relative,'relative_residual':residual})
    write(folder/'validation.json',{'complete':True,'n':n,'checks':checks})
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    main(21)
    main(61)
