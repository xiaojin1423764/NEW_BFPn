"""Test the actual MUSCL/Heun class against independent face-flux arrays."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_cuboid_equations import HERE, run

HARNESS = r'''
#include "spatial_transport.cuh"
#include <fstream>
#include <cmath>
#include <vector>
void save(const char* name,const std::vector<double>& v){std::ofstream f(name,std::ios::binary);f.write((char*)v.data(),v.size()*8);}
int main(){
 const int ny=6,nz=4,ng=9,na=4,count=(ny+1)*(nz+1)*ng*na;
 std::vector<double>initial(count),vel{.7,.3,-.4,.6,.2,-.5,-.6,-.2},out(count);
 for(int i=0;i<count;++i)initial[i]=sin(.37*i)+.2*cos(.13*i);
 save("initial.bin",initial);save("velocities.bin",vel);
 double *state,*omega;cudaMalloc(&state,count*8);cudaMalloc(&omega,vel.size()*8);
 cudaMemcpy(omega,vel.data(),vel.size()*8,cudaMemcpyHostToDevice);
 for(int limiter:{0,1,3})for(int preserve:{0,1})for(int large:{0,1}){
  SpatialTransportSolver solver(ny,nz,.2,.3);solver.setTransportLimiter(limiter);solver.setZeroYzInflow(true);
  cudaMemcpy(state,initial.data(),count*8,cudaMemcpyHostToDevice);
  solver.solveEq18(state,omega,ng,na,large?.8:.01,0,preserve);
  auto e=cudaDeviceSynchronize();if(e!=cudaSuccess)return 2;
  cudaMemcpy(out.data(),state,count*8,cudaMemcpyDeviceToHost);
  std::string name="transport_"+std::to_string(limiter)+"_"+std::to_string(preserve)+"_"+std::to_string(large)+".bin";save(name.c_str(),out);
 }
 cudaFree(state);cudaFree(omega);
}
'''


def slopes(x, axis, limiter):
    before=np.take(x,np.maximum(np.arange(x.shape[axis])-1,0),axis=axis)
    after=np.take(x,np.minimum(np.arange(x.shape[axis])+1,x.shape[axis]-1),axis=axis)
    back=x-before;forward=after-x
    if limiter==1:return np.zeros_like(x)
    def minmod(a,b):return np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
    if limiter==3:return minmod(2*back,minmod(.5*(back+forward),2*forward))
    # Algebraically equivalent superbee slope; avoid the production ratio.
    good=(back*forward>0)&(abs(forward)>=1e-10)
    return np.where(good,np.sign(forward)*np.maximum(np.minimum(2*abs(back),abs(forward)),
                                                   np.minimum(abs(back),2*abs(forward))),0.)


def divergence(x,vel,limiter):
    result=np.zeros_like(x)
    boundary=0.
    for axis,spacing,velocity in [(2,.2,vel[:,0]),(1,.3,vel[:,1])]:
        slope=slopes(x,axis,limiter)
        y=np.moveaxis(x,axis,0);s=np.moveaxis(slope,axis,0)
        face=np.zeros((y.shape[0]+1,*y.shape[1:]))
        face[1:-1]=np.where(velocity>=0,velocity*(y[:-1]+s[:-1]/2),
                           velocity*(y[1:]-s[1:]/2))
        face[0]=np.where(velocity<0,velocity*(y[0]-s[0]/2),0.)
        face[-1]=np.where(velocity>=0,velocity*(y[-1]+s[-1]/2),0.)
        result+=np.moveaxis(np.diff(face,axis=0)/spacing,0,axis)
        boundary+=(face[-1]-face[0]).sum()/spacing
    np.testing.assert_allclose(result.sum(),boundary,rtol=1e-12,atol=1e-12)
    return result


def audit(build,out):
    out.mkdir(parents=True,exist_ok=False)
    src=build/'source/src';cu=out/'transport.cu';cu.write_text(HARNESS)
    includes=[f'-I{p}' for p in (HERE/'venv/lib/python3.12/site-packages/nvidia').glob('*/include')]
    run(['/usr/local/cuda/bin/nvcc','-O2','-std=c++17','-arch=sm_120',f'-I{src}',*includes,
         cu,src/'spatial_transport.cu','-o',out/'transport'],out,'compile')
    run([out/'transport'],out,'run',cwd=out)
    x=np.fromfile(out/'initial.bin').reshape(9,5,7,4)
    vel=np.fromfile(out/'velocities.bin').reshape(4,2)
    checks=[]
    for limiter in (0,1,3):
        for preserve in (0,1):
            for large in (0,1):
                dt=.8 if large else .01
                substeps=max(1,int(np.ceil(dt*np.max(abs(vel[:,0])/.2+abs(vel[:,1])/.3)/.45)))
                expected=x.copy();step=dt/substeps
                for _ in range(substeps):
                    first=divergence(expected,vel,limiter);pred=expected-step*first
                    if not preserve:pred=np.maximum(pred,0)
                    expected=expected-step/2*(first+divergence(pred,vel,limiter))
                    if not preserve:expected=np.maximum(expected,0)
                got=np.fromfile(out/f'transport_{limiter}_{preserve}_{large}.bin').reshape(x.shape)
                err=float(abs(got-expected).max());assert err<1e-12,err
                checks.append(dict(limiter=limiter,preserve_sign=preserve,substeps=substeps,max_error=err))
    result=dict(complete=True,checks=checks,energy_planes=9,
                scope='Actual class including 8-plane chunking; four velocity sign combinations, zero inflow, MUSCL and first-order fluxes, both Heun stages, signed and clipped paths; discrete unweighted face-flux conservation',
                limitation='Not a grid-convergence test or proof that trapezoidal diagnostic weights exactly match the finite-volume boundary balance.')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(audit(args.build.resolve(),args.output.resolve()),indent=2))
