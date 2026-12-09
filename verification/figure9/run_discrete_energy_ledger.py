"""Read-only stage ledger for the locked water230 CN/Strang solver."""
import json
import os
import shutil
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, SOURCE, digest, write
from run_water230_depth_energy_order import DEFAULT_OUTPUT

OUT=DEFAULT_OUTPUT/'discrete_energy_ledger'

EXTRA=r'''
// Read-only energy-current and RHS moments. One block per energy group.
__global__ void ledgerMomentKernel(const double* F,const double* f,const double* source,
 const double* S,const double* sig,const double* T,double* result,
 int ng,int lanes,int na,int ny,int nz,double emin,double h,double density,
 double weight,bool penalty,bool noflux,bool operators){
 int g=blockIdx.x,tid=threadIdx.x;
 double sum[7]={0,0,0,0,0,0,0};
 for(int lane=tid;lane<lanes;lane+=blockDim.x){
  size_t k=static_cast<size_t>(g)*lanes+lane;
  int sp=lane/na,iy=sp%(ny+1),iz=sp/(ny+1),a=lane%na;
  double w=weight*projectedQMinusThreeHalves(a);
  if(iy==0||iy==ny)w*=.5;
  if(iz==0||iz==nz)w*=.5;
  double E=emin+(g+.5)*h;
  EnergyVec2 cur{F[k],f[k]};
  double moment=E*h*cur.x+h*h/6*cur.y;
  sum[0]+=w*moment; // longitudinal energy current, J psi (not q^-1 psi)
  sum[6]+=w*h*cur.x;
  if(operators){
   EnergyVec2 lo=g?EnergyVec2{F[k-lanes],f[k-lanes]}:EnergyVec2{0,0};
   EnergyVec2 hi=g+1<ng?EnergyVec2{F[k+lanes],f[k+lanes]}:EnergyVec2{0,0};
   double scale=projectedSqrtQ(a);
   auto op=applyStrictEnergyOperator(g,ng,lo,cur,hi,S,sig,T,h,density,penalty,true,true,noflux,scale);
   auto stop=applyStrictEnergyOperator(g,ng,lo,cur,hi,S,sig,T,h,density,penalty,false,false,noflux,scale);
   sum[1]-=w*(E*h*op.x+h*h/6*op.y);
   sum[2]-=w*(E*h*stop.x+h*h/6*stop.y);
   sum[3]+=w*max(sig[g],0.)*scale*moment;
   if(g==0)sum[4]+=w*density*scale*emin*max(S[0],0.)*(cur.x-cur.y);
   if(source)sum[5]+=w*E*h*source[k];
  }
 }
 __shared__ double buf[7*256];
 for(int j=0;j<7;++j)buf[j*256+tid]=sum[j];
 __syncthreads();
 for(int off=128;off;off/=2){
  if(tid<off)for(int j=0;j<7;++j)buf[j*256+tid]+=buf[j*256+tid+off];
  __syncthreads();
 }
 if(tid==0)for(int j=0;j<7;++j)result[7*g+j]=buf[j*256];
}

static std::vector<double> ledgerMoments(const double* F,const double* f,const double* source,
 const double* S,const double* sig,const double* T,int ng,int ny,int nz,int na,
 double emin,double h,double density,double weight,bool penalty,bool noflux,
 bool operators,cudaStream_t stream){
 static double* device=nullptr;
 static int allocated=0;
 if(allocated<ng*7){
  if(device)CUDA_CHECK(cudaFree(device));
  CUDA_CHECK(cudaMalloc(&device,ng*7*sizeof(double)));allocated=ng*7;
 }
 ledgerMomentKernel<<<ng,256,0,stream>>>(F,f,source,S,sig,T,device,
  ng,(ny+1)*(nz+1)*na,na,ny,nz,emin,h,density,weight,penalty,noflux,operators);
 CUDA_CHECK(cudaGetLastError());
 std::vector<double> host(ng*7),out(7,0.);
 CUDA_CHECK(cudaMemcpyAsync(host.data(),device,ng*7*sizeof(double),cudaMemcpyDeviceToHost,stream));
 CUDA_CHECK(cudaStreamSynchronize(stream));
 for(int g=0;g<ng;++g)for(int j=0;j<7;++j)out[j]+=host[7*g+j];
 return out;
}
'''

ENERGY_CAPTURE=r'''
    auto ledger_read=[&](const double* a,const double* b){
      return ledgerMoments(a,b,source,S_s,sigma_c,T_c,grid.Ng,grid.Ny,grid.Nz,n_angle,
       grid.energy_min,grid.dg,phys.energy_density,grid.du*grid.dv*grid.dy*grid.dz,
       phys.t_weighted_sipg_penalty,phys.strict_t_noflux_boundary,true,stream);
    };
    auto old_m=ledger_read(F,f_F),new_m=ledger_read(F_new,f_F_new);
    static std::ofstream ledger_file("cn_energy_ledger.csv");
    static int ledger_call=0;
    if(ledger_call==0)ledger_file<<"call,secondary,dt,energy_old,energy_new,removal_old,removal_new,stopping_old,stopping_new,loss_old,loss_new,cutoff_old,cutoff_new,source_energy,cn_residual\n";
    double residual=new_m[0]-old_m[0]+dt*.5*(old_m[1]+new_m[1])-dt*old_m[5];
    ledger_file<<std::setprecision(17)<<ledger_call++<<','<<is_secondary<<','<<dt<<','
     <<old_m[0]<<','<<new_m[0]<<','<<old_m[1]<<','<<new_m[1]<<','
     <<old_m[2]<<','<<new_m[2]<<','<<old_m[3]<<','<<new_m[3]<<','
     <<old_m[4]<<','<<new_m[4]<<','<<old_m[5]<<','<<residual<<'\n';
'''

STAGE_START=r'''
        const bool ledger_secondary=F==d_F1.data();
        auto ledger_current=[&](){
          return ledgerMoments(F,f_F,nullptr,nullptr,nullptr,nullptr,
           grid.Ng,grid.Ny,grid.Nz,n_angle,grid.energy_min,grid.dg,phys.energy_density,
           grid.du*grid.dv*grid.dy*grid.dz,phys.t_weighted_sipg_penalty,
           phys.strict_t_noflux_boundary,false,stream)[0];
        };
        static std::ofstream stage_file("transport_angle_ledger.csv");
        static int stage_call=0;
        if(stage_call==0)stage_file<<"call,secondary,energy_before,energy_after_transport1,energy_after_angle,energy_after_transport2\n";
        double ledger_before=ledger_current();
'''


def prepare():
    OUT.mkdir(exist_ok=True)
    source=OUT/'source'
    if not (OUT/'source.patch').exists():
        if not source.exists():shutil.copytree(SOURCE,source)
        path=source/'src/bfpm_solver.cu';text=path.read_text()
        anchor='__global__ void strictEnergyDepositionLaneKernel('
        assert text.count(anchor)==1
        text=text.replace(anchor,EXTRA+'\n'+anchor,1)
        a=text.index('void BFPnSolver::strictEnergyStepFullInto(')
        b=text.index('\nvoid BFPnSolver::stepCoupled(',a)
        part=text[a:b];end=part.rfind('\n}')
        part=part[:end]+ENERGY_CAPTURE+part[end:]
        text=text[:a]+part+text[b:]
        a=text.index('    auto transport_angle_transport = [&](')
        b=text.index('    auto save_primary_endpoint = [&]',a)
        part=text[a:b]
        anchor='        if (!phys.no_transport) {'
        assert part.count(anchor)==2
        part=part.replace(anchor,STAGE_START+anchor,1)
        anchor='        if (!phys.no_angle) {'
        part=part.replace(anchor,'        double ledger_t1=ledger_current();\n'+anchor,1)
        a2=part.rindex('        if (!phys.no_transport) {')
        part=part[:a2]+'        double ledger_angle=ledger_current();\n'+part[a2:]
        anchor='    };'
        end=part.rindex(anchor)
        part=part[:end]+part[end:].replace(anchor,
            '        double ledger_t2=ledger_current();\n'
            '        stage_file<<std::setprecision(17)<<stage_call++<<\',\'<<ledger_secondary<<\',\'<<ledger_before<<\',\'<<ledger_t1<<\',\'<<ledger_angle<<\',\'<<ledger_t2<<\'\\n\';\n'+anchor,1)
        text=text[:a]+part+text[b:];path.write_text(text)
        diff=subprocess.run(['diff','-u',str(SOURCE/'src/bfpm_solver.cu'),str(path)],capture_output=True,text=True)
        assert diff.returncode==1;(OUT/'source.patch').write_text(diff.stdout)
    build=OUT/'build'
    with (OUT/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    return build/'bfp_full_metric_solver'


def run(binary,label,nx,steps=None):
    folder=OUT/label
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):return
    folder.mkdir(exist_ok=True)
    baseline=DEFAULT_OUTPUT/f'nx{nx}_ng500'
    manifest=json.loads((baseline/'run_manifest.json').read_text())
    for path,sha in manifest['inputs_sha256'].items():assert digest(path)==sha
    assert digest(manifest['stopping_table'])==manifest['stopping_table_sha256']
    steps=steps or nx
    command=manifest['command'].copy();command[0]=str(binary);command[1]=str(steps)
    for flag,value in (('--time',steps*40/nx),('--lx',steps*40/nx),('--output-dir',folder)):
        command[command.index(flag)+1]=str(value)
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
    for key in ('BFPN_AUDIT_STOPPING_DELTA','BFPN_FULL_METRIC_SINE_ANGLE_FILE','BFPN_PCG_REFERENCE'):env.pop(key,None)
    write(folder/'run_manifest.json',{**manifest,'command':command,'binary_sha256':digest(binary),
        'source_patch_sha256':digest(OUT/'source.patch'),'diagnostic':'Read-only CN endpoint and split-stage energy ledger'})
    started=time.time();write(folder/'status.json',{'complete':False,'started_unix':started})
    print(f'Start {label}',flush=True)
    with (folder/'run.log').open('w') as log:
        p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',{'pid':p.pid});assert p.wait()==0
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    r=np.genfromtxt(baseline/'dose_components_audit.csv',delimiter=',',names=True)[:steps]
    errors={k:float(max(abs(d[k]-r[k]))) for k in d.dtype.names}
    assert len(d)==steps and max(errors.values())<1e-10,errors
    cn=np.genfromtxt(folder/'cn_energy_ledger.csv',delimiter=',',names=True)
    stage=np.genfromtxt(folder/'transport_angle_ledger.csv',delimiter=',',names=True)
    assert len(cn)==4*steps and len(stage)==2*steps
    assert all(np.isfinite(cn[k]).all() for k in cn.dtype.names)
    assert max(abs(cn['cn_residual']))<1e-9
    audits=[dict(x.split('=',1) for x in line.split() if '=' in x) for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for a in audits:
        assert int(a['over_1e-9'])==int(a['significant_breakdown'])==int(a['significant_maxiter'])==0
        assert float(a['max_true_rel'])<1e-9
    write(folder/'status.json',{'complete':True,'seconds':time.time()-started,'baseline_errors':errors,
        'max_cn_residual':float(max(abs(cn['cn_residual']))),'pcg_audits':audits})
    print(f'Finish {label}: {time.time()-started:.1f}s',flush=True)


if __name__=='__main__':
    binary=prepare()
    for label,nx,steps in (('smoke',1000,10),('nx1000',1000,None),('nx2000',2000,None)):
        write(OUT/'status.json',{'complete':False,'current':label})
        run(binary,label,nx,steps)
    write(OUT/'status.json',{'complete':True})
