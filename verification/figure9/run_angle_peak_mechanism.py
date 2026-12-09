"""Isolate primary angle/energy coupling on a reduced transverse grid."""
import json
import os
import shutil
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT,SOURCE,BASELINE,digest,write

OUT=ROOT/'water230_angle_peak_mechanism'

EXTRA=r'''
__constant__ int angleAuditFlatEnergy;
__device__ double angleAuditEnergyScale(int a){
 return angleAuditFlatEnergy?1.:projectedSqrtQ(a);
}
__global__ void angleAuditMoments(const double* F,const double* f,double* out,
 int ng,int na,int ny,int nz,double du,double dv,double dy,double dz){
 int g=blockIdx.x,tid=threadIdx.x,lanes=(ny+1)*(nz+1)*na;
 double v[8]={};
 for(int lane=tid;lane<lanes;lane+=blockDim.x){
  int a=lane%na,sp=lane/na,iy=sp%(ny+1),iz=sp/(ny+1);
  // Capture actual geometry even in the flat-energy experiment.
  double q=projectedQ(a),r2=q-1.;
  double w=du*dv*dy*dz/(q*sqrt(q));
  if(iy==0||iy==ny)w*=.5;if(iz==0||iz==nz)w*=.5;
  size_t k=static_cast<size_t>(g)*lanes+lane;
  double weights[4]={w,w*sqrt(q),w*r2,w*r2*r2};
  for(int j=0;j<4;++j){v[2*j]+=weights[j]*F[k];v[2*j+1]+=weights[j]*f[k];}
 }
 __shared__ double buf[8*256];
 for(int j=0;j<8;++j)buf[j*256+tid]=v[j];__syncthreads();
 for(int d=128;d;d/=2){if(tid<d)for(int j=0;j<8;++j)buf[j*256+tid]+=buf[j*256+tid+d];__syncthreads();}
 if(tid==0)for(int j=0;j<8;++j)out[8*g+j]=buf[j*256];
}
static void angleAuditCapture(const double* F,const double* f,int ng,int na,int ny,int nz,
 double du,double dv,double dy,double dz,const char* phase){
 static double* device=nullptr;
 if(!device)CUDA_CHECK(cudaMalloc(&device,ng*8*sizeof(double)));
 angleAuditMoments<<<ng,256>>>(F,f,device,ng,na,ny,nz,du,dv,dy,dz);
 CUDA_CHECK(cudaGetLastError());std::vector<double> host(ng*8);
 CUDA_CHECK(cudaMemcpy(host.data(),device,ng*8*sizeof(double),cudaMemcpyDeviceToHost));
 static std::ofstream end("primary_moments.bin",std::ios::binary);
 static std::ofstream before("before_angle_moments.bin",std::ios::binary);
 static std::ofstream after("after_angle_moments.bin",std::ios::binary);
 std::ofstream* file=std::string(phase)=="end"?&end:(std::string(phase)=="before"?&before:&after);
 file->write(reinterpret_cast<const char*>(host.data()),host.size()*sizeof(double));
 if(!*file)throw std::runtime_error("Cannot write angle audit");
}
'''


def prepare():
    OUT.mkdir(exist_ok=True);source=OUT/'source'
    if not source.exists():
        shutil.copytree(SOURCE,source)
        path=source/'src/bfpm_solver.cu';text=path.read_text()
        # Replace explicit sqrt(q) in energy operators and their matching scores;
        # angular geometry/operator and J=q^-3/2 are retained.
        text=text.replace('projectedSqrtQ(', 'angleAuditEnergyScale(')
        anchor='__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator('
        assert text.count(anchor)==1;text=text.replace(anchor,EXTRA+'\n'+anchor,1)
        anchor='void BFPnSolver::computeTransportCrossSection() {'
        text=text.replace(anchor,anchor+r'''
    int flat=std::getenv("BFPN_ANGLE_AUDIT_FLAT_ENERGY")?1:0;
    CUDA_CHECK(cudaMemcpyToSymbol(angleAuditFlatEnergy,&flat,sizeof(int)));
''',1)
        capture='angleAuditCapture(F_state,f_F_state,grid.Ng,grid.Nmu*grid.Nom,grid.Ny,grid.Nz,grid.du,grid.dv,grid.dy,grid.dz,'
        a=text.index('void BFPnSolver::stepPrimary(int ');b=text.index('\nvoid BFPnSolver::stepPrimaryEnergyOnly(',a)
        part=text[a:b]
        anchor='    if (!phys.no_angle) {'
        part=part.replace(anchor,'    '+capture+'"before");\n'+anchor,1)
        anchor='    phase_start = Clock::now();\n    primary_energy();'
        assert part.count(anchor)==1
        part=part.replace(anchor,'    '+capture+'"after");\n'+anchor,1)
        end=part.rfind('\n}');part=part[:end]+'\n    '+capture+'"end");\n'+part[end:]
        text=text[:a]+part+text[b:];path.write_text(text)
        angle=source/'src/angle_diffusion.cu';s=angle.read_text()
        # Split each requested angle update into equal CN substeps, preserving
        # total angular evolution time and the outer Strang depth step.
        anchor='void AngleDiffusionSolver::solveEq19('
        a=s.index(anchor);brace=s.index('{',a)
        s=s[:brace+1]+r'''
    static thread_local bool inside=false;
    if(!inside){
        const char* value=std::getenv("BFPN_ANGLE_AUDIT_SUBSTEPS");
        const int count=value?std::atoi(value):1;
        if(count>1){inside=true;for(int i=0;i<count;++i)solveEq19(F,sig_trg,nyz,Ng,dt/count,density,stream);inside=false;return;}
    }
'''+s[brace+1:];angle.write_text(s)
        for name in ('bfpm_solver.cu','angle_diffusion.cu'):
            d=subprocess.run(['diff','-u',str(SOURCE/'src'/name),str(source/'src'/name)],capture_output=True,text=True)
            assert d.returncode==1;(OUT/(name+'.patch')).write_text(d.stdout)
    build=OUT/'build'
    with (OUT/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    return build/'bfp_full_metric_solver'


def run(binary,n,flat=False,noangle=False,substeps=1,length=2.):
    label=f'n{n}_'+('flat_energy' if flat else 'full')+('_no_angle' if noangle else '')+(f'_sub{substeps}' if substeps>1 else '')
    if length!=2.:label+=f'_L{length:.9g}'
    folder=OUT/label
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):return
    folder.mkdir(exist_ok=True)
    manifest=json.loads((BASELINE/'run_manifest.json').read_text())
    for path,sha in manifest['inputs_sha256'].items():assert digest(path)==sha
    assert digest(manifest['stopping_table'])==manifest['stopping_table_sha256']
    command=manifest['command'].copy();command[0]=str(binary)
    if '--save-energy-moments' in command:command.remove('--save-energy-moments')
    for flag,value in (('--ny',1),('--nz',1),('--ly',.6),('--lz',.6),('--nmu',n),('--nom',n),('--lu',length),('--lv',length),('--output-dir',folder)):
        command[command.index(flag)+1]=str(value)
    command+=['--primary-only','--no-transport']
    if noangle:command+=['--no-angle']
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
    for name in ('BFPN_ANGLE_AUDIT_FLAT_ENERGY','BFPN_ANGLE_AUDIT_SUBSTEPS','BFPN_FULL_METRIC_SINE_ANGLE_FILE','BFPN_PCG_REFERENCE','BFPN_AUDIT_STOPPING_DELTA'):env.pop(name,None)
    if flat:env['BFPN_ANGLE_AUDIT_FLAT_ENERGY']='1'
    env['BFPN_ANGLE_AUDIT_SUBSTEPS']=str(substeps)
    write(folder/'run_manifest.json',{**manifest,'command':command,'binary_sha256':digest(binary),
        'grid':{'nx':2000,'ny':1,'nz':1,'ng':500,'nmu':n,'nom':n},
        'diagnostic':{'primary_only':True,'no_transport':True,'flat_energy':flat,'angle_substeps':substeps,'angle_domain_length':length},
        'moment_columns':['J_mean','J_slope','qinv_mean','qinv_slope','J_r2_mean','J_r2_slope','J_r4_mean','J_r4_slope']})
    started=time.time();write(folder/'status.json',{'complete':False,'started_unix':started})
    print('Start '+label,flush=True)
    with (folder/'run.log').open('w') as log:
        p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',{'pid':p.pid});assert p.wait()==0,folder/'run.log'
    for name in ('primary','before_angle','after_angle'):
        m=np.fromfile(folder/f'{name}_moments.bin').reshape(2000,500,8)
        assert np.isfinite(m).all()
    y=np.loadtxt(folder/'idd_output.txt');assert len(y)==2000 and np.isfinite(y).all()
    audits=[dict(x.split('=',1) for x in line.split() if '=' in x) for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    for a in audits:
        assert int(a['over_1e-9'])==int(a['significant_breakdown'])==int(a['significant_maxiter'])==0
        assert float(a['max_true_rel'])<1e-9
    write(folder/'status.json',{'complete':True,'seconds':time.time()-started,'raw_peak':float(max(y[:,1])),
        'moments_sha256':digest(folder/'primary_moments.bin')})
    print(f'Finish {label}: {time.time()-started:.1f}s peak={max(y[:,1]):.9g}',flush=True)


if __name__=='__main__':
    binary=prepare()
    for n,flat,noangle,sub in ((11,False,False,1),(21,False,False,1),(41,False,False,1),
            (11,True,False,1),(21,True,False,1),(41,True,False,1),
            (11,False,True,1),(41,False,True,1),(41,False,False,2)):
        write(OUT/'status.json',{'complete':False,'current':[n,flat,noangle,sub]})
        run(binary,n,flat,noangle,sub)
    write(OUT/'status.json',{'complete':True})
