"""Original-PDE control: SIPG on the P1 projection of T*psi directly."""
import json
import os
import shutil
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, digest, write
from verify_stopping_derivative import function

OUT=ROOT/'product_T_control'
SOURCE=ROOT/'water230_nonuniform_primary_verified/source'
BASE=ROOT/'measured_T_repair/nominal'

PRODUCT=r'''
    // Same PDE: 1/2 d_E^2(T psi), without a discrete product-rule split.
    // P1 L2 projection of the product of linear T_h and linear psi_h.
    if (productTControl && include_t_terms) {
        auto product = [&](int j, EnergyVec2 v) -> EnergyVec2 {
            if(j<0 || j>=Ng) return {0.,0.};
            double a=max(T_c[Ng+j],0.),b=max(T_c[Ng+j+1],0.);
            double mean=.5*(a+b),slope=.5*(b-a);
            return {mean*v.x+slope*v.y/3.,mean*v.y+slope*v.x};
        };
        EnergyVec2 a=product(g-1,lo),b=product(g,cur),c=product(g+1,hi);
        double jl=a.x+a.y-b.x+b.y,jh=b.x+b.y-c.x+c.y;
        double dl=(a.y+b.y)*inv_h,dh=(b.y+c.y)*inv_h;
        double q1=(dh-dl)*inv_h-2.*(jh-jl)*inv_h2;
        double q2=3.*(dh+dl)*inv_h+3.*(jh+jl)*inv_h2
                 -12.*b.y*inv_h2-6.*(jh+jl)*inv_h2;
        out.x+=.5*density*q1;out.y+=.5*density*q2;
        return out;
    }
'''


def prepare():
    OUT.mkdir(exist_ok=True)
    original=(SOURCE/'src/bfpm_solver.cu').read_text()
    candidate=original.replace('__constant__ int angleAuditFlatEnergy;',
                               '__constant__ int angleAuditFlatEnergy;\n__constant__ int productTControl;')
    anchor='    // The second term in Eq. (17): d_E((d_E T) psi).'
    assert candidate.count(anchor)==1
    candidate=candidate.replace(anchor,PRODUCT+'\n'+anchor)
    anchor='void BFPnSolver::computeTransportCrossSection() {'
    candidate=candidate.replace(anchor,anchor+'''
    int product=std::getenv("BFPN_PRODUCT_T_CONTROL")?1:0;
    if(product && phys.strict_t_noflux_boundary)
        throw std::runtime_error("Product-T control supports homogeneous exterior only");
    CUDA_CHECK(cudaMemcpyToSymbol(productTControl,&product,sizeof(int)));
''')
    source=OUT/'source'
    if not source.exists():shutil.copytree(SOURCE,source)
    p=source/'src/bfpm_solver.cu'
    if p.read_text()!=original:assert p.read_text()==candidate
    p.write_text(candidate)
    result=subprocess.run(['diff','-u',str(SOURCE/'src/bfpm_solver.cu'),str(p)],capture_output=True,text=True)
    assert result.returncode==1
    (OUT/'source.patch').write_text(result.stdout)
    verify(original,candidate)
    binary=OUT/'build/bfp_full_metric_solver'
    if not binary.exists():
        with (OUT/'build.log').open('w') as f:
            subprocess.run(['cmake','-S',str(ROOT),'-B',str(OUT/'build'),f'-DSOURCE={source}',
                '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],stdout=f,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['cmake','--build',str(OUT/'build'),'--target','bfp_full_metric_solver','-j','2'],
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    return binary


def verify(original,candidate):
    signature='__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator('
    old=function(original,signature).replace('applyStrictEnergyOperator','oldOperator')
    new=function(candidate,signature)
    harness=r'''
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <vector>
using std::max;
#define __device__
#define __forceinline__ inline
namespace Numerics {constexpr double EPSILON=1e-30;}
struct EnergyVec2 {double x,y;};
int productTControl=1;
OLD
NEW
int main(){
 double equivalence=0.,boundary_difference=0.;
 for(int n:{100,200,400,800}){
  double h=259./n;std::vector<double>S(n+1,0.),sig(n,0.),T(2*n+1,.1);
  std::vector<EnergyVec2>u(n),exact(n);
  // 8-point Gauss quadrature independent of DG operator algebra.
  double z[]={-.9602898564975363,-.7966664774136267,-.5255324099163290,-.1834346424956498,
               .1834346424956498,.5255324099163290,.7966664774136267,.9602898564975363};
  double w[]={.1012285362903763,.2223810344533745,.3137066458778873,.3626837833783620,
              .3626837833783620,.3137066458778873,.2223810344533745,.1012285362903763};
  for(int g=0;g<n;g++){
   double E=1+(g+.5)*h;
   u[g]={0,0};exact[g]={0,0};
   for(int k=0;k<8;k++){
    double e=E+.5*h*z[k],d=e-100.,p=std::exp(-d*d/225.);
    double dp=-2*d/225.*p,ddp=(4*d*d/(225.*225.)-2./225.)*p;
    double rhs=.5*((.1+.001*e)*ddp+.002*dp);
    u[g].x+=.5*w[k]*p;u[g].y+=1.5*w[k]*z[k]*p;
    exact[g].x+=.5*w[k]*rhs;exact[g].y+=1.5*w[k]*z[k]*rhs;
   }
  }
  auto call=[&](int g,bool old){
   auto a=g?u[g-1]:EnergyVec2{0,0},b=u[g],c=g+1<n?u[g+1]:EnergyVec2{0,0};
   return old?oldOperator(g,n,a,b,c,S.data(),sig.data(),T.data(),h,1,true,true,false,false)
             :applyStrictEnergyOperator(g,n,a,b,c,S.data(),sig.data(),T.data(),h,1,true,true,false,false);
  };
  auto smooth=u;
  for(int g=0;g<n;g++)u[g]={std::sin(1.37*g),std::cos(.93*g)};
  for(int g=0;g<n;g++){
   auto a=call(g,true),b=call(g,false);
   double difference=max(std::abs(a.x-b.x),std::abs(a.y-b.y));
   if(g>0 && g<n-1)equivalence=max(equivalence,difference);
   else boundary_difference=max(boundary_difference,difference);
  }
  u=smooth;
  for(int g=0;g<n;g++)T[g]=.1+.001*(1+(g+.5)*h);
  for(int g=0;g<=n;g++)T[n+g]=.1+.001*(1+g*h);
  double er=0,erold=0,mm=0,em=0;
  for(int g=0;g<n;g++){
   auto a=call(g,false),b=call(g,true);double E=1+(g+.5)*h;
   er+=h*(std::pow(a.x-exact[g].x,2)+std::pow(a.y-exact[g].y,2)/3);
   erold+=h*(std::pow(b.x-exact[g].x,2)+std::pow(b.y-exact[g].y,2)/3);
   mm+=h*a.x;em+=E*h*a.x+h*h/6*a.y;
  }
  std::cout<<n<<","<<std::setprecision(17)<<std::sqrt(er)<<","<<std::sqrt(erold)<<","<<mm<<","<<em<<"\n";
 }
 std::cerr<<std::setprecision(17)<<equivalence<<" "<<boundary_difference<<"\n";
}
'''.replace('OLD',old).replace('NEW',new)
    path=OUT/'verify_operator.cpp';path.write_text(harness)
    subprocess.run(['g++','-O2',str(path),'-o',str(OUT/'verify_operator')],check=True)
    result=subprocess.run([str(OUT/'verify_operator')],capture_output=True,text=True,check=True)
    (OUT/'manufactured_convergence.csv').write_text('groups,product_l2,split_l2,mass_rate,energy_rate\n'+result.stdout)
    a=np.loadtxt(OUT/'manufactured_convergence.csv',delimiter=',',skiprows=1)
    interior,boundary=map(float,result.stderr.split())
    assert interior<1e-12
    assert np.all(np.abs(a[:,3:])<1e-11)
    assert np.all(np.diff(a[:,1])<0) and a[-1,1]<a[0,1]/4
    write(OUT/'operator_verification.json',dict(complete=True,
        constant_T_interior_max_difference=interior,constant_T_boundary_difference=boundary,
        boundary_note='Split operator sets exterior T=0 and adds a discrete dT drift even for constant interior T. Product operator imposes exterior T*psi=0 directly; boundary equivalence is not expected.',
        max_abs_moment=float(np.abs(a[:,3:]).max()),
        convergence=a.tolist(),source_sha256=digest(OUT/'source/src/bfpm_solver.cu')))


def run(binary,label,enabled=True,steps=2000,short=False,noflux=False):
    folder=OUT/label;folder.mkdir(exist_ok=True)
    cmd=json.loads((BASE/'run_manifest.json').read_text())['command'].copy()
    cmd[0]=str(binary);cmd[1]=str(steps);cmd[cmd.index('--output-dir')+1]=str(folder)
    if short:
        for flag in ('--time','--lx'):cmd[cmd.index(flag)+1]='.2'
    if noflux:cmd+=['--strict-t-noflux-boundary']
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',BFPN_ANGLE_MESH_ALPHA='3',BFPN_FULL_MODEL_CAPTURE='1')
    if enabled:env['BFPN_PRODUCT_T_CONTROL']='1'
    manifest=dict(command=cmd,binary_sha256=digest(binary),
        source_sha256=digest(OUT/'source/src/bfpm_solver.cu'),
        environment={k:v for k,v in env.items() if k.startswith('BFPN_')})
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        assert json.loads((folder/'run_manifest.json').read_text())==manifest
        return
    write(folder/'run_manifest.json',manifest);write(folder/'status.json',dict(complete=False))
    start=time.monotonic();print('Start',label,flush=True)
    with (folder/'run.log').open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    a=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(a)==steps and all(np.isfinite(a[k]).all() for k in a.dtype.names)
    audits=[dict(v.split('=',1) for v in line.split() if '=' in v) for line in
            (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for v in audits:
        assert float(v['max_true_rel'])<1e-9
        assert all(int(v[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
    error=None
    if short and not enabled:
        b=np.genfromtxt(BASE/'dose_components_audit.csv',delimiter=',',names=True)
        error=max(float(abs(a[k]-b[k][:steps]).max()) for k in a.dtype.names)
        assert error<1e-10
    write(folder/'status.json',dict(complete=True,seconds=time.monotonic()-start,
                                   pcg_audits=audits,off_regression_max_error=error))
    print('Finish',label,flush=True)


if __name__=='__main__':
    binary=prepare()
    run(binary,'off_regression',False,10,True)
    run(binary,'product')
    run(binary,'product_dx_half',steps=4000)
    run(binary,'split_noflux',False,noflux=True)
