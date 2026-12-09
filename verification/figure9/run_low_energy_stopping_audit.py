"""Water230 11x11: actual-state S rescoring and low-energy weak-integral control.

Copies the locked optimized PCG source into a new directory. One diagnostic
kernel records physical stopping-weighted P1 moments. An opt-in correction
replaces only the stopping volume integral below 10 MeV by the exact integral
of the fine, piecewise-linear input table against P1. Energy faces, flux,
source, T, loss, depth/angle/lateral grids are unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT/'eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle11/fluka_S'
SOURCE = BASELINE.parents[1]/'source'
DEFAULT_OUTPUT = ROOT/'low_energy_stopping_water230_angle11'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2)+'\n')


def integrate_coefficients(table, edges, cap):
    """Exact integrals of (fine S - coarse linear S)*[1,phi2], below cap."""
    x, s = table[:,0], table[:,1]
    h = edges[1]-edges[0]
    face = np.interp(edges,x,s)
    delta = np.zeros((len(edges)-1,2))
    z,w = np.polynomial.legendre.leggauss(2)
    for g,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        upper=min(hi,cap)
        if upper<=lo:
            continue
        knots=np.r_[lo,x[(x>lo)&(x<upper)],upper]
        E=(knots[:-1,None]+knots[1:,None])/2+np.diff(knots)[:,None]/2*z
        xi=2*(E-(lo+hi)/2)/h
        linear=(1-xi)/2*face[g]+(1+xi)/2*face[g+1]
        diff=np.interp(E,x,s)-linear
        delta[g,0]=np.sum(np.diff(knots)/2*np.sum(w*diff,axis=1))
        delta[g,1]=np.sum(np.diff(knots)/2*np.sum(w*diff*xi,axis=1))
    return delta


EXTRA = r'''
// Isolated audit: exact fine-table stopping-volume corrections, 500 groups.
__constant__ double auditStoppingDelta[1000];
__global__ void auditPhysicalStoppingMoments(
    const double* F,const double* f,const double* S,const double* s,
    double* result,int lanes,int nangle,int Ny,int Nz,double weight) {
    int g=blockIdx.x,tid=threadIdx.x;
    double val[4]={0,0,0,0};
    for(int lane=tid;lane<lanes;lane+=blockDim.x){
        int angle=lane%nangle,sp=lane/nangle,iy=sp%(Ny+1),iz=sp/(Ny+1);
        double w=weight/projectedQ(angle);
        if(iy==0||iy==Ny)w*=.5;
        if(iz==0||iz==Nz)w*=.5;
        size_t k=static_cast<size_t>(g)*lanes+lane;
        val[0]+=w*F[k];val[1]+=w*f[k];val[2]+=w*S[k];val[3]+=w*s[k];
    }
    __shared__ double buf[4*256];
    for(int j=0;j<4;++j)buf[j*256+tid]=val[j];
    __syncthreads();
    for(int offset=128;offset;offset/=2){
        if(tid<offset)for(int j=0;j<4;++j)buf[j*256+tid]+=buf[j*256+tid+offset];
        __syncthreads();
    }
    if(tid==0)for(int j=0;j<4;++j)result[4*g+j]=buf[j*256];
}
'''

INITIALIZE = r'''
    // The default zero correction leaves the energy operator unchanged.
    if(grid.Ng!=500 || fabs(phys.density-1.)>1e-14 || !phys.trapezoidal_yz)
        throw std::runtime_error("Stopping audit requires water rho=1, Ng=500, trapezoidal yz");
    std::vector<double> audit_delta(1000,0.);
    if(const char* file=std::getenv("BFPN_AUDIT_STOPPING_DELTA")){
        std::ifstream input(file,std::ios::binary);
        input.read(reinterpret_cast<char*>(audit_delta.data()),1000*sizeof(double));
        if(!input)throw std::runtime_error("Cannot read exact stopping moments");
    }
    CUDA_CHECK(cudaMemcpyToSymbol(auditStoppingDelta,audit_delta.data(),1000*sizeof(double)));
'''

CAPTURE = r'''
            // One record per final depth: [group][primary phi1,phi2,secondary phi1,phi2].
            static double* audit_device_moments=nullptr;
            static std::vector<double> audit_host_moments(grid.Ng*4);
            static std::ofstream audit_moment_file("physical_stopping_moments.bin",std::ios::binary);
            if(!audit_device_moments)
                CUDA_CHECK(cudaMalloc(&audit_device_moments,grid.Ng*4*sizeof(double)));
            auditPhysicalStoppingMoments<<<grid.Ng,256>>>(
                d_F.data(),d_f_F.data(),d_F1.data(),d_f_F1.data(),audit_device_moments,
                static_cast<int>(nyz*n_angle),static_cast<int>(n_angle),grid.Ny,grid.Nz,
                grid.du*grid.dv*grid.dy*grid.dz);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(audit_host_moments.data(),audit_device_moments,
                grid.Ng*4*sizeof(double),cudaMemcpyDeviceToHost));
            audit_moment_file.write(reinterpret_cast<const char*>(audit_host_moments.data()),
                grid.Ng*4*sizeof(double));
            if(!audit_moment_file)throw std::runtime_error("Cannot write physical stopping moments");
'''


def prepare(output):
    source=output/'source'
    if source.exists():
        raise RuntimeError(f'Refusing to overwrite source: {source}')
    shutil.copytree(SOURCE,source)
    p=source/'src/bfpm_solver.cu'
    text=p.read_text()
    edits=[
        ('__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(',EXTRA+'\n__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator('),
        ('    // The second term in Eq. (17): d_E((d_E T) psi).',
         '    out.y -= 6.0*density*inv_h2*(auditStoppingDelta[2*g]*cur.x + auditStoppingDelta[2*g+1]*cur.y);\n\n    // The second term in Eq. (17): d_E((d_E T) psi).'),
        ('void BFPnSolver::computeStoppingPower() {','void BFPnSolver::computeStoppingPower() {\n'+INITIALIZE),
        ('            static int audit_step = 0;',CAPTURE+'\n            static int audit_step = 0;'),
    ]
    for old,new in edits:
        assert text.count(old)==1,(old,text.count(old))
        text=text.replace(old,new)
    p.write_text(text)
    diff=subprocess.run(['diff','-u',str(SOURCE/'src/bfpm_solver.cu'),str(p)],capture_output=True,text=True)
    assert diff.returncode==1
    (output/'source.patch').write_text(diff.stdout)
    build=output/'build'
    with (output/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}',
                        '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    return build/'bfp_full_metric_solver'


def run(output,binary,label,steps,delta=None):
    folder=output/label
    folder.mkdir()
    baseline=json.loads((BASELINE/'run_manifest.json').read_text())
    for file,sha in baseline['inputs_sha256'].items():
        assert digest(file)==sha,file
    assert digest(baseline['stopping_table'])==baseline['stopping_table_sha256']
    command=baseline['command'].copy()
    command[0]=str(binary);command[1]=str(steps)
    for flag,value in (('--time',steps*.02),('--lx',steps*.02),('--output-dir',folder)):
        command[command.index(flag)+1]=str(value)
    env=os.environ.copy()
    for name in ('BFPN_FULL_METRIC_SINE_ANGLE_FILE','BFPN_PCG_REFERENCE','BFPN_AUDIT_STOPPING_DELTA'):
        env.pop(name,None)
    env['OPENBLAS_NUM_THREADS']='1'
    if delta is not None:
        env['BFPN_AUDIT_STOPPING_DELTA']=str(delta)
    started=time.time()
    manifest={**baseline,'command':command,'binary_sha256':digest(binary),'started_unix':started,
              'grid':{**baseline['grid'],'nx':steps},'audit_stopping_delta':str(delta) if delta else None,
              'audit_stopping_delta_sha256':digest(delta) if delta else None,
              'source_patch_sha256':digest(output/'source.patch'),
              'runner_sha256':digest(__file__),
              'physical_moments_layout':'float64 little endian [steps,500,4], columns primary1,primary2,secondary1,secondary2; integral q^-1 psi dy dz du dv'}
    write(folder/'run_manifest.json',manifest)
    write(folder/'status.json',{'complete':False,'started_unix':started})
    print(f'Starting {label}: {steps} steps',flush=True)
    with (folder/'run.log').open('w') as log:
        process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',{'pid':process.pid})
        code=process.wait()
    assert code==0,f'{label} failed: see {folder}/run.log'
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(d)==steps and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    np.testing.assert_allclose(d['depth_cm'],np.arange(1,steps+1)*.02,rtol=0,atol=1e-11)
    moments=np.fromfile(folder/'physical_stopping_moments.bin').reshape(steps,500,4)
    assert np.isfinite(moments).all()
    audits=[dict(x.split('=',1) for x in line.split() if '=' in x)
            for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for a in audits:
        assert int(a['over_1e-9'])==0 and int(a['significant_breakdown'])==0 and int(a['significant_maxiter'])==0
        assert float(a['max_true_rel'])<1e-9
    status={'complete':True,'seconds':time.time()-started,'steps':steps,
            'moments_sha256':digest(folder/'physical_stopping_moments.bin'),'pcg_audits':audits}
    if delta is None:
        ref=np.genfromtxt(BASELINE/'dose_components_audit.csv',delimiter=',',names=True)[:steps]
        errors={k:float(np.max(abs(d[k]-ref[k]))) for k in d.dtype.names}
        assert max(errors.values())<1e-10,errors
        status['baseline_max_absolute_column_errors']=errors
        a=np.loadtxt(folder/'energy_moments.txt');b=np.loadtxt(BASELINE/'energy_moments.txt',max_rows=steps*500)
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    write(folder/'status.json',status)
    print(f'Finished {label}: {status["seconds"]:.1f}s',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=p.parse_args()
    output=args.output.resolve();output.mkdir(exist_ok=False)
    started=time.time()
    write(output/'status.json',{'complete':False,'phase':'prepare','started_unix':started})
    try:
        manifest=json.loads((BASELINE/'run_manifest.json').read_text())
        table=np.loadtxt(manifest['stopping_table'],delimiter=',',skiprows=1)
        edges=np.linspace(1.,260.,501)
        for cap in (2.,5.,10.,260.):
            integrate_coefficients(table,edges,cap).astype('float64').tofile(output/f'delta_below_{cap:g}MeV.bin')
        # Consistency against exact linear coefficients: a globally affine S has zero correction.
        affine=np.column_stack((table[:,0],3+2*table[:,0]))
        np.testing.assert_allclose(integrate_coefficients(affine,edges,10.),0,rtol=0,atol=1e-12)
        binary=prepare(output)
        for label,steps,delta in (
            ('smoke_baseline',10,None),
            ('baseline_capture',2000,None),
            ('fine_S_below10_transport',2000,output/'delta_below_10MeV.bin')):
            write(output/'status.json',{'complete':False,'phase':label,'started_unix':started})
            run(output,binary,label,steps,delta)
        write(output/'status.json',{'complete':True,'phase':'solver_runs_complete','seconds':time.time()-started})
        print(output,flush=True)
    except BaseException as exc:
        write(output/'status.json',{'complete':False,'error':repr(exc),'seconds':time.time()-started})
        raise


if __name__=='__main__':
    main()
