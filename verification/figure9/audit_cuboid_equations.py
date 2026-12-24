"""Recheck actual cuboid kernels against independent weak forms and short runs.

Read-only with respect to frozen data; outputs go to a new audit directory.
GPU tests are small, sequential checks, not full production calculations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from verify_stopping_derivative import function

HERE = Path(__file__).resolve().parent
CUDA = HERE.parents[1]/'docs/projected_boltzmann/solver/cuda'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, output, name, cwd=None):
    result = subprocess.run([str(v) for v in command], cwd=cwd, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (output/(name+'.log')).write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f'{name}: exit {result.returncode}\n{result.stdout[-4000:]}')
    return result.stdout


def energy_weak_form(source, output):
    text = (source/'src/bfpm_solver.cu').read_text()
    op = function(text, '__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(')
    host = op.replace('__device__ __forceinline__', '', 1)
    program = r'''
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
using std::max;
namespace Numerics { constexpr double EPSILON=1e-30; }
struct EnergyVec2 { double x,y; };
OPERATOR
int main() {
 const int n=17; const double h=.4,rho=1.37,scale=1.29;
 std::vector<double>S(n+1),T(2*n+1),sig(n); std::vector<EnergyVec2>u(n);
 for(int g=0;g<=n;++g){S[g]=2+.03*g+.001*g*g;T[n+g]=.07+.0003*g*g;}
 for(int g=0;g<n;++g){T[g]=.5*(T[n+g]+T[n+g+1]);sig[g]=.02+.001*g;u[g]={sin(.71*g)+.2,cos(.43*g)*.3};}
 std::cout<<std::setprecision(17);
 for(int kind=0;kind<4;++kind)for(int weighted=0;weighted<2;++weighted)for(int nf=0;nf<2;++nf){
  auto s=S,t=T,loss=sig;
  if(kind!=0&&kind!=3)std::fill(s.begin(),s.end(),0.);
  if(kind!=1&&kind!=3)std::fill(t.begin(),t.end(),0.);
  if(kind!=2&&kind!=3)std::fill(loss.begin(),loss.end(),0.);
  for(int g=0;g<n;++g){auto zero=EnergyVec2{0,0};
   auto r=applyStrictEnergyOperator(g,n,g?u[g-1]:zero,u[g],g+1<n?u[g+1]:zero,
       s.data(),loss.data(),t.data(),h,rho,weighted,kind==1||kind==3,kind==2||kind==3,nf,scale);
   std::cout<<kind<<','<<weighted<<','<<nf<<','<<g<<','<<r.x<<','<<r.y<<'\n';
  }
 }
}
'''.replace('OPERATOR',host)
    cpp = output/'energy_weak_form.cpp'
    cpp.write_text(program)
    binary = output/'energy_weak_form'
    run(['g++','-O2','-std=c++17',cpp,'-o',binary],output,'energy_compile')
    actual = np.loadtxt(run([binary],output,'energy_values').splitlines(),delimiter=',')
    n,h,rho,scale=17,.4,1.37,1.29
    g=np.arange(n);faces=np.arange(n+1)
    states=np.column_stack((np.sin(.71*g)+.2,np.cos(.43*g)*.3))
    S=2+.03*faces+.001*faces**2
    Tf=.07+.0003*faces**2; Tc=(Tf[:-1]+Tf[1:])/2; sig=.02+.001*g
    xi,w=np.polynomial.legendre.leggauss(4)
    expected=[]
    for kind,weighted,nf,cell,_,_ in actual:
        kind,weighted,nf,cell=map(int,(kind,weighted,nf,cell))
        u=states[cell]; lo=states[cell-1] if cell else np.zeros(2)
        hi=states[cell+1] if cell+1<n else np.zeros(2)
        # Assemble a weak residual against [1,xi]; divide by exact DG masses.
        residual=np.zeros(2); mass=np.array([h,h/3])
        if kind in (0,3):
            left=S[cell]*(u[0]-u[1]);right=S[cell+1]*(hi[0]-hi[1])
            coeff=(S[cell]*(1-xi)+S[cell+1]*(1+xi))/2
            volume=h/2*np.sum(w*coeff*(u[0]+u[1]*xi))
            residual+=np.array([right-left,right+left-2/h*volume])*rho*scale
        if kind in (1,3):
            tl=Tc[cell-1] if cell else (Tc[cell] if nf else 0.)
            th=Tc[cell+1] if cell+1<n else (Tc[cell] if nf else 0.)
            # d_E(T' psi), with the documented centred coefficient derivative.
            vl=(Tc[cell]-tl)/h;vr=(th-Tc[cell])/h
            left=vl*(u[0]-u[1]);right=vr*(hi[0]-hi[1])
            residual+=.5*rho*scale*np.array([right-left,right+left-(vl+vr)*u[0]])
            # SIPG bilinear form, explicitly evaluated for each test basis.
            jump_l=lo.sum()-u[0]+u[1];jump_r=u.sum()-hi[0]+hi[1]
            grad_l=Tf[cell]*(lo[1]+u[1])/h;grad_r=Tf[cell+1]*(u[1]+hi[1])/h
            if nf and cell==0:jump_l=grad_l=0.
            if nf and cell==n-1:jump_r=grad_r=0.
            a_l=2*Tf[cell]/h if weighted else 2.
            a_r=2*Tf[cell+1]/h if weighted else 2.
            for mode in range(2):
                test_l=1 if mode==0 else -1;test_r=1
                deriv=0 if mode==0 else 2/h
                volume=-deriv*(2*u[1]/h)*(h/2)*np.sum(w*((1-xi)*Tf[cell]+(1+xi)*Tf[cell+1])/2)
                boundary=grad_r*test_r-grad_l*test_l
                symmetric=.5*deriv*(Tf[cell+1]*jump_r+Tf[cell]*jump_l)
                penalty=-a_r*jump_r*test_r+a_l*jump_l*test_l
                residual[mode]+=.5*rho*scale*(volume+boundary+symmetric+penalty)
        if kind in (2,3):residual-=scale*sig[cell]*states[cell]*mass
        expected.append(residual/mass)
    expected=np.asarray(expected)
    error=float(np.max(abs(actual[:,4:]-expected)/(1+abs(expected))))
    assert error<1e-12,error
    np.savetxt(output/'independent_weak_reference.csv',
               np.column_stack((actual[:,:4],expected)),delimiter=',')
    return dict(cases=len(actual),max_scaled_error=error,operator_sha256=hashlib.sha256(op.encode()).hexdigest(),
                scope='S/T/loss separately and together; weak quadrature; boundary and penalty variants; signed P1 states; non-unit density and off-axis scale')


def dose_all_terms(source, output):
    """GPU dose reduction versus the independently assembled weak residuals."""
    source_text=(source/'src/bfpm_solver.cu').read_text()
    op=function(source_text,'__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(')
    kernel=function(source_text,'__global__ void strictEnergyDepositionLaneKernel(')
    harness=r'''
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
using std::max;
namespace Numerics { constexpr double EPSILON=1e-30; }
struct EnergyVec2 { double x,y; };
__device__ double projectedSqrtQ(int){return 1.29;}
__device__ double projectedQMinusThreeHalves(int){return 1./(1.29*1.29*1.29);}
OPERATOR
KERNEL
template<class T> T* device(const std::vector<T>& a){
 T* p;cudaMalloc(&p,a.size()*sizeof(T));
 cudaMemcpy(p,a.data(),a.size()*sizeof(T),cudaMemcpyHostToDevice);return p;
}
int main(){
 const int n=17;const double h=.4,rho=1.37;
 std::vector<double>S(n+1),T(2*n+1),sig(n),F(n),f(n),en(n+1),ones(n,1.);
 for(int g=0;g<=n;++g){S[g]=2+.03*g+.001*g*g;T[n+g]=.07+.0003*g*g;en[g]=1+g*h;}
 for(int g=0;g<n;++g){T[g]=.5*(T[n+g]+T[n+g+1]);sig[g]=.02+.001*g;F[g]=sin(.71*g)+.2;f[g]=cos(.43*g)*.3;}
 auto df=device(F),df2=device(f),de=device(en),dones=device(ones);double *out;cudaMalloc(&out,sizeof(double));
 std::cout<<std::setprecision(17);
 for(int kind=0;kind<4;++kind)for(int weighted=0;weighted<2;++weighted)for(int nf=0;nf<2;++nf){
  auto s=S,t=T,loss=sig;
  if(kind!=0&&kind!=3)std::fill(s.begin(),s.end(),0.);
  if(kind!=1&&kind!=3)std::fill(t.begin(),t.end(),0.);
  if(kind!=2&&kind!=3)std::fill(loss.begin(),loss.end(),0.);
  auto ds=device(s),dt=device(t),dl=device(loss);
  strictEnergyDepositionLaneKernel<<<1,32,32*sizeof(double)>>>(df,df2,nullptr,nullptr,nullptr,nullptr,
   ds,dl,dt,de,out,n,1,0,1,1,0,0,h,rho,.7,false,false,false,false,false,weighted,
   kind==1||kind==3,kind==2||kind==3,nf,dones,nullptr,n);
  if(cudaDeviceSynchronize()!=cudaSuccess)return 2;
  double value;cudaMemcpy(&value,out,sizeof(double),cudaMemcpyDeviceToHost);
  std::cout<<kind<<','<<weighted<<','<<nf<<','<<value<<'\n';
  cudaFree(ds);cudaFree(dt);cudaFree(dl);
 }
 cudaFree(df);cudaFree(df2);cudaFree(de);cudaFree(dones);cudaFree(out);
}
'''.replace('OPERATOR',op).replace('KERNEL',kernel)
    cu=output/'dose_all_terms.cu';cu.write_text(harness)
    run(['/usr/local/cuda/bin/nvcc','-O2','-std=c++17','-arch=sm_120',cu,
         '-o',output/'dose_all_terms'],output,'dose_all_terms_compile')
    actual=np.loadtxt(run([output/'dose_all_terms'],output,'dose_all_terms_values').splitlines(),delimiter=',')
    weak=np.loadtxt(output/'independent_weak_reference.csv',delimiter=',')
    errors=[]
    for kind,weighted,nf,value in actual:
        group=weak[np.all(weak[:,:3]==[kind,weighted,nf],axis=1)]
        mid=1+(group[:,3]+.5)*.4
        expected=-np.sum(mid*group[:,4]*.4+group[:,5]*.4**2/6)*.7/(1.37*1.29**3)
        errors.append(abs(value-expected)/(1+abs(expected)))
    assert max(errors)<1e-12,max(errors)
    return dict(cases=len(actual),max_scaled_error=max(errors),
                kernel_sha256=hashlib.sha256(kernel.encode()).hexdigest(),
                scope='GPU dose S/T/loss separately and together against independent weak quadrature; signed modes, off-axis Jacobian, density division, both boundary and penalty variants')


def small_runs(build, output):
    baseline=json.loads((HERE/'eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle11/fluka_S/run_manifest.json').read_text())
    command=baseline['command'].copy();command[0]=str(build/'build/bfp_full_metric_solver');command[1]='8'
    # Full angular/source coupling on a tiny transverse domain with short depth;
    # preserve the production spatial spacing and all physical coefficients.
    overrides={'--ny':'4','--nz':'4','--ng':'64','--time':'.16','--lx':'.16','--ly':'1.6','--lz':'1.6'}
    for flag,value in overrides.items():command[command.index(flag)+1]=value
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    histories=[];audits=[]
    for cache in (True,False):
        folder=output/('cached' if cache else 'uncached');folder.mkdir()
        cmd=command.copy();cmd[cmd.index('--output-dir')+1]=str(folder)
        if not cache:cmd.remove('--cache-strict-energy-factors')
        with (folder/'run.log').open('w') as f:
            subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
        d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        assert len(d)==8 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
        np.testing.assert_allclose(d['primary_material'],d['last_primary'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(d['primary_material']+d['secondary_material'],d['last_total'],rtol=0,atol=1e-12)
        log=(folder/'run.log').read_text()
        a=[dict(item.split('=',1) for item in line.split() if '=' in item)
           for line in log.splitlines() if line.startswith('PCG_AUDIT ')]
        assert len(a)==2
        for item in a:
            assert all(int(item[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
            assert float(item['max_true_rel'])<1e-9
        histories.append(d);audits.extend(a)
    diff=max(float(np.max(abs(histories[0][k]-histories[1][k]))) for k in histories[0].dtype.names)
    assert diff<1e-12,diff
    return dict(steps=8,max_cache_difference=diff,pcg_audits=audits,
                scope='Tiny coupled run; Eq.10.8+10.9 identities; not grid convergence or physical validation')


def highest_source_group(build, output, legacy_build=None):
    """A synthetic positive top-energy kernel must not lose its angular row."""
    folder=output/'highest_source_group';folder.mkdir()
    data=folder/'synthetic_source';data.mkdir()
    np.savetxt(data/'cross_total.txt',np.full(500,.01))
    np.savetxt(data/'data_cross.txt',np.tile([2.,3.,1.],(500,1)))
    baseline=json.loads((HERE/'eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle11/fluka_S/run_manifest.json').read_text())
    cmd=baseline['command'].copy();cmd[1]='2'
    values={'--ny':'2','--nz':'2','--ng':'32','--time':'.04','--lx':'.04',
            '--ly':'.8','--lz':'.8','--energy':'259','--secondary-data':str(data)}
    for flag,value in values.items():cmd[cmd.index(flag)+1]=value
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    result={}
    for name,root in [('fixed',build),('before',legacy_build)]:
        if root is None:continue
        target=folder/name;target.mkdir()
        cmd[0]=str(root/'build/bfp_full_metric_solver');cmd[cmd.index('--output-dir')+1]=str(target)
        with (target/'run.log').open('w') as f:
            subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        (target/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
        d=np.genfromtxt(target/'secondary_kernel_audit.csv',delimiter=',',names=True)
        result[name]={k:float(d[-1][k]) for k in ('source_group','E_mid_MeV','energy_probability_sum',
                        'angular_row_probability_min','angular_row_probability_max','active')}
    assert result['fixed']['angular_row_probability_min']>1-1e-12
    assert result['fixed']['angular_row_probability_max']<1+1e-12
    assert result['fixed']['active']==1
    if legacy_build is not None:
        assert result['before']['angular_row_probability_max']==0
        assert result['before']['active']==0
    result['scope']='Synthetic kernel; proves highest-group source omission and repair, not a physical input modification.'
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--legacy-build',type=Path,help='Optional pre-fix build for highest-source-group negative control')
    args=parser.parse_args();build=args.build.resolve();out=args.output.resolve();source=build/'source'
    out.mkdir(parents=True,exist_ok=False)
    result={'energy_weak_form':energy_weak_form(source,out)}
    result['dose_all_terms']=dose_all_terms(source,out)
    result['angle_host']=run([build/'build/test_full_metric_angle','--host-only'],out,'angle_host')
    result['source_energy']=run([build/'build/test_projected_source_energy'],out,'source_energy')
    # Copy the driver so quoted includes resolve to the audited production header.
    test=out/'test_projected_source.cu';shutil.copy2(CUDA/'test_projected_source.cu',test)
    run(['/usr/local/cuda/bin/nvcc','-O2','-std=c++17','-arch=sm_120',
         '-DBFPN_TEST_SEPARATED_SOURCE',f'-I{source}/src',test,'-o',out/'test_source'],out,'source_compile')
    result['source_gpu']=run([out/'test_source'],out,'source_gpu')
    result['angle_gpu']=run([build/'build/test_full_metric_angle'],out,'angle_gpu')
    result['short_coupled_runs']=small_runs(build,out)
    result['highest_source_group']=highest_source_group(build,out,args.legacy_build.resolve() if args.legacy_build else None)
    result['complete']=True
    result['build_manifest_sha256']=digest(build/'build_manifest.json')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
