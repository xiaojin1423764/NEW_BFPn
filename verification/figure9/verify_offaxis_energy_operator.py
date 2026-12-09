"""Audit production energy operator homogeneity and both GPU factor layouts.

Extract functions verbatim from the locked production source. Compare angular
lanes to CPU sparse LU of the AXIAL operator at independently rescaled dt.
Isolate S, T and sigma; additionally use exact loss and Gaussian moment laws.
"""
import json
import subprocess

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu

from run_low_energy_stopping_audit import ROOT, SOURCE, digest, write
from verify_stopping_derivative import function

OUT=ROOT/'offaxis_energy_audit/operator_validation'
SRC=SOURCE/'src'

HARNESS=r'''
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "projected_weights.cuh"
namespace Numerics { constexpr double EPSILON=1e-30; }
struct EnergyVec2 {double x,y;};
struct EnergyMat2 {double a00,a01,a10,a11;};
__constant__ int audit_nom,audit_nmu;
__constant__ double audit_du,audit_dv;
__device__ double projectedQDevice(int a){return projectedQ(a,audit_nom,audit_nmu,audit_du,audit_dv);}
FUNCTIONS
#define CK(x) do{auto e=(x);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}while(0)
template<class T>T* dev(const std::vector<T>& x){T* p;CK(cudaMalloc(&p,x.size()*sizeof(T)));CK(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
void save(const std::string& s,const std::vector<double>& x){std::ofstream f(s,std::ios::binary);f.write((char*)x.data(),x.size()*8);if(!f)throw std::runtime_error("save failed");}
int main(){
 const int n=500,nom=11,nmu=7,na=nom*nmu,nyz=2,lanes=nyz*na;
 const double h=259./n,du=1.6/(nom+1),dv=2.4/(nmu+1),rho=1.757,dt=.01;
 CK(cudaMemcpyToSymbol(audit_nom,&nom,4));CK(cudaMemcpyToSymbol(audit_nmu,&nmu,4));
 CK(cudaMemcpyToSymbol(audit_du,&du,8));CK(cudaMemcpyToSymbol(audit_dv,&dv,8));
 std::ofstream checks("homogeneity.csv");checks<<"case,weighted,noflux,max_scaled_error\n";
 for(int kind=0;kind<5;++kind){
  std::vector<double>S(n+1),T(2*n+1),sig(n),initial(n*lanes),slope(n*lanes),geometry(na*3);
  for(int g=0;g<=n;++g){double E=1+g*h;S[g]=(kind==0||kind==3)?4.+.01*E:0.;T[n+g]=(kind==1||kind==3)?.06+.0002*E:0.;}
  for(int g=0;g<n;++g){double E=1+(g+.5)*h;sig[g]=(kind==2||kind==3||kind==4)?(kind==4?.17:.01+.0001*E):0.;T[g]=(kind==1||kind==3)?.06+.0002*E:0.;}
  if(kind==4)std::fill(S.begin(),S.end(),0.);
  for(int a=0;a<na;++a){geometry[3*a]=projectedQ(a,nom,nmu,du,dv);geometry[3*a+1]=(a%nom-nom/2)*du;geometry[3*a+2]=(a/nom-nmu/2)*dv;}
  for(int weighted:{0,1})for(int nf:{0,1}){
   double worst=0;
   for(int a=0;a<na;++a)for(int g=0;g<n;++g){
    double c=std::sqrt(geometry[3*a]);EnergyVec2 lo{sin(.2*g),cos(.3*g)},cu{cos(.4*g),sin(.7*g)},hi{sin(.3*g),cos(.5*g)};
    auto x=applyStrictEnergyOperator(g,n,lo,cu,hi,S.data(),sig.data(),T.data(),h,rho,weighted,true,true,nf,c);
    auto z=applyStrictEnergyOperator(g,n,lo,cu,hi,S.data(),sig.data(),T.data(),h,rho,weighted,true,true,nf,1.);
    worst=std::max(worst,std::abs(x.x-c*z.x)/(1+std::abs(c*z.x)));
    worst=std::max(worst,std::abs(x.y-c*z.y)/(1+std::abs(c*z.y)));
   }
   checks<<kind<<','<<weighted<<','<<nf<<','<<std::setprecision(17)<<worst<<'\n';
  }
  // Three-point blocks of the scale=1 operator, independently applied on CPU.
  std::vector<double>blocks(n*3*4);
  for(int g=0;g<n;++g)for(int side=0;side<3;++side)for(int k=0;k<2;++k){
   EnergyVec2 z{0,0},unit{k==0?1.:0.,k==1?1.:0.};
   auto x=applyStrictEnergyOperator(g,n,side==0?unit:z,side==1?unit:z,side==2?unit:z,
       S.data(),sig.data(),T.data(),h,rho,true,true,true,false,1.);
   blocks[(g*3+side)*4+k]=x.x;blocks[(g*3+side)*4+2+k]=x.y;
  }
  for(int g=0;g<n;++g)for(int p=0;p<nyz;++p)for(int a=0;a<na;++a){
   double E=1+(g+.5)*h,z=(E-150)/4;
   double f=exp(-.5*z*z)/(4*sqrt(2*3.14159265358979323846));
   // p=0 smooth physically relevant state, p=1 signed high dynamic range.
   initial[g*lanes+p*na+a]=p==0?f:sin(.17*g+.11*a)*pow(10.,-((a+g)%5));
   slope[g*lanes+p*na+a]=p==0?(-z/4*f*h/2):.2*cos(.13*g+.19*a)*pow(10.,-((a+g)%5));
  }
  std::string tag="case"+std::to_string(kind);
  save(tag+"_blocks.bin",blocks);save(tag+"_initial.bin",initial);save(tag+"_slope.bin",slope);
  save("geometry.bin",geometry);
  auto ds=dev(S),dtc=dev(T),dsig=dev(sig),df=dev(initial),dff=dev(slope);
  auto out=dev(initial),outf=dev(slope);std::vector<double>fac(na*20*n);auto factors=dev(fac);
  // Exercise BOTH production storage layouts (coalesced and streaming).
  for(int layout=0;layout<2;++layout){
   CK(cudaMemcpy(df,initial.data(),initial.size()*8,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(dff,slope.data(),slope.size()*8,cudaMemcpyHostToDevice));
   if(layout==0)factorCoalescedEnergyKernel<<<(na+127)/128,128>>>(factors,ds,dsig,dtc,n,dt,h,rho,true,false,na);
   else factorStrictStreamingEnergyKernel<<<(na+127)/128,128>>>(factors,ds,dsig,dtc,n,dt,h,rho,true,false,na);
   for(int step=1;step<=25;++step){
    if(layout==0)coalescedEnergyDgCnKernel<<<(lanes+127)/128,128>>>(df,dff,out,outf,nullptr,nullptr,factors,n,lanes,dt,false,na);
    else strictStreamingEnergyDgCnKernel<<<(lanes+127)/128,128>>>(df,dff,out,outf,nullptr,nullptr,factors,n,lanes,dt,false,na);
    std::swap(df,out);std::swap(dff,outf);
    if(step==1||step==25){
     CK(cudaDeviceSynchronize());std::vector<double>x(initial.size()),y(slope.size());
     CK(cudaMemcpy(x.data(),df,x.size()*8,cudaMemcpyDeviceToHost));CK(cudaMemcpy(y.data(),dff,y.size()*8,cudaMemcpyDeviceToHost));
     auto name=tag+"_layout"+std::to_string(layout)+"_step"+std::to_string(step);
     save(name+"_psi1.bin",x);save(name+"_psi2.bin",y);
    }
   }
  }
  CK(cudaFree(ds));CK(cudaFree(dtc));CK(cudaFree(dsig));CK(cudaFree(df));CK(cudaFree(dff));CK(cudaFree(out));CK(cudaFree(outf));CK(cudaFree(factors));
 }
}
'''


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    text=(SRC/'bfpm_solver.cu').read_text()
    names=['__device__ __forceinline__ EnergyVec2 energyMatVec(',
           '__device__ __forceinline__ EnergyMat2 energyMatMul(',
           '__device__ __forceinline__ EnergyMat2 energyMatInv(',
           '__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(',
           '__device__ __forceinline__ EnergyMat2 loadEnergyBlock(',
           '__device__ __forceinline__ void storeEnergyBlock(',
           '__global__ void factorStrictStreamingEnergyKernel(',
           '__global__ void strictStreamingEnergyDgCnKernel(',
           '__global__ void factorCoalescedEnergyKernel(',
           '__global__ void coalescedEnergyDgCnKernel(']
    extracted=[function(text,name) for name in names]
    host=[]
    for name,s in zip(names,extracted):
        if not name.startswith('__global__'):s=s.replace('__device__ __forceinline__','__host__ __device__ __forceinline__',1)
        host.append(s)
    harness=HARNESS.replace('FUNCTIONS','\n\n'.join(host))
    cu=OUT/'energy_scale_audit.cu';cu.write_text(harness)
    compile=['/usr/local/cuda/bin/nvcc','-O2','-std=c++17','-arch=sm_120','-I'+str(SRC),str(cu),'-o',str(OUT/'energy_scale_audit')]
    with (OUT/'build.log').open('w') as f:subprocess.run(compile,stdout=f,stderr=subprocess.STDOUT,check=True)
    with (OUT/'run.log').open('w') as f:subprocess.run([str(OUT/'energy_scale_audit')],cwd=OUT,stdout=f,stderr=subprocess.STDOUT,check=True)
    h=259/500;na=77;nyz=2
    geo=np.fromfile(OUT/'geometry.bin').reshape(na,3)
    homo=np.genfromtxt(OUT/'homogeneity.csv',delimiter=',',names=True)
    assert np.max(homo['max_scaled_error'])<1e-12
    rows=[]
    for case in range(5):
        block=np.fromfile(OUT/f'case{case}_blocks.bin').reshape(500,3,2,2)
        row=[];col=[];val=[]
        for g in range(500):
            for side in range(3):
                other=g+side-1
                if 0<=other<500:
                    for i in range(2):
                        for j in range(2):row.append(2*g+i);col.append(2*other+j);val.append(block[g,side,i,j])
        a=coo_matrix((val,(row,col)),shape=(1000,1000)).tocsc();ident=eye(1000,format='csc')
        initial=np.stack([np.fromfile(OUT/f'case{case}_initial.bin').reshape(500,2,na),
                          np.fromfile(OUT/f'case{case}_slope.bin').reshape(500,2,na)],axis=1).reshape(1000,2,na)
        for node in [0,5,38,41,76]:
            c=np.sqrt(geo[node,0]);ds=.01*c
            left=splu(ident-ds/2*a);right=ident+ds/2*a
            ref=initial[:,:,node].copy()
            for step in range(1,26):
                ref=left.solve(right@ref)
                if step not in [1,25]:continue
                for layout in [0,1]:
                    actual=np.stack([np.fromfile(OUT/f'case{case}_layout{layout}_step{step}_psi{k}.bin').reshape(500,2,na)
                                     for k in [1,2]],axis=1).reshape(1000,2,na)[:,:,node]
                    rel=float(np.linalg.norm(actual-ref)/np.linalg.norm(ref))
                    mx=float(abs(actual-ref).max());assert rel<1e-11,(case,node,step,layout,rel)
                    r=dict(case=case,node=node,sqrtq=float(c),layout=layout,steps=step,relative_L2=rel,max_abs=mx)
                    if case==4:
                        factor=(1-.5*.01*c*.17)/(1+.5*.01*c*.17)
                        exact=initial[:,:,node]*factor**step
                        err=float(np.linalg.norm(actual-exact)/np.linalg.norm(exact))
                        assert err<1e-12;r['exact_loss_CN_relative_L2']=err
                    rows.append(r)
    write(OUT/'validation.json',dict(complete=True,
        max_operator_homogeneity_scaled_error=float(np.max(homo['max_scaled_error'])),
        operator_checks=len(homo),gpu_reference_checks=len(rows),rows=rows,
        source_sha256=digest(SRC/'bfpm_solver.cu'),
        function_sha256={name:__import__('hashlib').sha256(s.encode()).hexdigest() for name,s in zip(names,extracted)},
        case_definitions=['S only','T only','sigma only','S+T+sigma','constant sigma exact law'],
        scope='Production extracted functions; rectangular77 angle nodes, nyz2, rho1.757; weighted/unweighted SIPG and both T boundary flags for homogeneity; GPU two layouts use weighted SIPG/default boundary.',
        reference='CPU sparse LU of axial matrix at ds=sqrt(q)*dx; exact CN scalar loss; this validates geometry scaling, not independent DG spatial algebra.'))
    print('Operator max scaling error',np.max(homo['max_scaled_error']))
    print('GPU vs CPU path-scaled max relL2',max(r['relative_L2'] for r in rows))


if __name__=='__main__':main()
