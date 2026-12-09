"""Extend isolated angle/energy controls: finer grids, equal h and domain checks."""
import json
import shutil
import subprocess

import run_angle_peak_mechanism as mechanism
from run_low_energy_stopping_audit import ROOT,digest,write

OUT=ROOT/'water230_angle_peak_resolution'


def prepare():
    OUT.mkdir(exist_ok=True);source=OUT/'source'
    if not source.exists():
        shutil.copytree(mechanism.OUT/'source',source)
        path=source/'src/angle_diffusion.cu';s=path.read_text()
        # At most 4096 nodes, eight per CUDA thread. Same recurrence and residual.
        a=s.index('__global__ void optimizedPcgKernel(');b=s.index('__global__ void integratedAngularEnergyMomentKernel(',a)
        part=s[a:b].replace('[4]','[8]').replace('t<4','t<8')
        part=part.replace('__global__ void optimizedPcgKernel(', '__global__ __launch_bounds__(512,1) void optimizedPcgKernel(')
        s=s[:a]+part+s[b:]
        s=s.replace('n_angle > 2048','n_angle > 4096').replace('at most 2048','at most 4096')
        anchor='        optimizedPcgKernel<<<plane_count,threads_per_plane,2*n_angle*sizeof(double),stream>>>('
        assert s.count(anchor)==1
        s=s.replace(anchor,'''        if(2*n_angle*sizeof(double)>48000){
            FM_CUDA_CHECK(cudaFuncSetAttribute(optimizedPcgKernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,2*n_angle*sizeof(double)));
        }
'''+anchor,1)
        path.write_text(s)
        diff=subprocess.run(['diff','-u',str(mechanism.OUT/'source/src/angle_diffusion.cu'),str(path)],capture_output=True,text=True)
        assert diff.returncode==1;(OUT/'extended_pcg.patch').write_text(diff.stdout)
    path=source/'src/angle_diffusion.cu';s=path.read_text()
    anchor='    integratedAngularEnergyMomentKernel<<<'
    optin='''    if(shared_bytes>48000){
        FM_CUDA_CHECK(cudaFuncSetAttribute(integratedAngularEnergyMomentKernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    }
'''
    if optin not in s:
        assert s.count(anchor)==1
        path.write_text(s.replace(anchor,optin+anchor,1))
    s=path.read_text()
    s=s.replace('    return warp_sums[0];','    double result=warp_sums[0];\n    __syncthreads();\n    return result;')
    s=s.replace('__syncthreads();return make_double2(scratch[0],scratch[1]);',
        '__syncthreads();double2 result=make_double2(scratch[0],scratch[1]);__syncthreads();return result;')
    path.write_text(s)
    diff=subprocess.run(['diff','-u',str(mechanism.OUT/'source/src/angle_diffusion.cu'),str(path)],capture_output=True,text=True)
    assert diff.returncode==1;(OUT/'extended_pcg.patch').write_text(diff.stdout)
    build=OUT/'build'
    with (OUT/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    return build/'bfp_full_metric_solver'


if __name__=='__main__':
    binary=prepare()
    mechanism.OUT=OUT
    cases=[(41,2.,1),(61,2.,1),(41,84/62,1),(41,1.,1),(21,.5,1),(41,.5,1),
           (61,1.,1),(41,.5,2),(61,2.,2)]
    for n,length,sub in cases:
        write(OUT/'status.json',{'complete':False,'current':[n,length,sub]})
        mechanism.run(binary,n,substeps=sub,length=length)
    # Expanded kernel must reproduce previous 41-grid baseline before interpretation.
    import numpy as np
    old=ROOT/'water230_angle_peak_mechanism/n41_full'
    new=OUT/'n41_full'
    a=np.loadtxt(old/'idd_output.txt');b=np.loadtxt(new/'idd_output.txt')
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
    write(OUT/'status.json',{'complete':True,'kernel41_dose_max_error':float(np.max(abs(a-b))),
        'binary_sha256':digest(binary)})
