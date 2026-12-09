"""Score water230 Eq.10.8/10.9 with q=1 on the unchanged full-metric psi."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, BASELINE, SOURCE, digest, write
from verify_stopping_derivative import function

DEFAULT_OUTPUT=ROOT/'small_angle_dose_water230_angle11'


def prepare(output):
    source=output/'source';shutil.copytree(SOURCE,source)
    path=source/'src/bfpm_solver.cu';text=path.read_text()
    kernel=function(text,'__global__ void strictEnergyDepositionLaneKernel(')
    small=kernel.replace('strictEnergyDepositionLaneKernel','smallAngleDoseLaneKernel',1)
    for old in ('projectedSqrtQ((lane_start + lane) % NmuNom)',
                'projectedQMinusThreeHalves(angle_weight_index)'):
        assert old in small
        small=small.replace(old,'1.0')
    assert 'projectedSqrtQ' not in small and 'projectedQMinusThreeHalves' not in small
    text=text.replace(kernel,kernel+'\n\n// Diagnostic only: q=1 in score, original psi and energy operator unchanged.\n'+small,1)
    a=text.index('        auto strict_idd = [&](')
    b=text.index('\n        double value = strict_idd(',a)
    score_lambda=text[a:b].replace('auto strict_idd =','auto small_angle_idd =',1).replace('strictEnergyDepositionLaneKernel<<<','smallAngleDoseLaneKernel<<<')
    text=text[:b]+'\n'+score_lambda+text[b:]
    anchor='            static int audit_step = 0;'
    assert text.count(anchor)==1
    capture=r'''
            static int small_angle_step=0;
            static std::ofstream small_angle_file("small_angle_dose.csv");
            if(small_angle_step==0)
                small_angle_file<<"depth_cm,primary_eq108,secondary_eq109,total_eq108_109,primary_continuous\n";
            const double sa_p=small_angle_idd(d_F.data(),d_f_F.data(),
                d_primary_S_s.data(),d_primary_sigma_c.data(),d_primary_T_c.data(),true,false,nullptr,false);
            const double sa_s=small_angle_idd(d_F1.data(),d_f_F1.data(),
                d_S_s.data(),d_sigma_c.data(),d_T_c.data(),true,false,nullptr,false);
            const double sa_pc=small_angle_idd(d_F.data(),d_f_F.data(),
                d_primary_S_s.data(),d_primary_sigma_c.data(),d_primary_T_c.data(),false,false,nullptr,false);
            small_angle_file<<std::setprecision(17)<<(++small_angle_step)*grid.dt<<','
                <<sa_p<<','<<sa_s<<','<<sa_p+sa_s<<','<<sa_pc<<'\n';
            if(!small_angle_file)throw std::runtime_error("Cannot write small-angle score");
'''
    text=text.replace(anchor,capture+'\n'+anchor,1);path.write_text(text)
    difference=subprocess.run(['diff','-u',str(SOURCE/'src/bfpm_solver.cu'),str(path)],capture_output=True,text=True)
    assert difference.returncode==1;(output/'source.patch').write_text(difference.stdout)
    build=output/'build'
    with (output/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    return build/'bfp_full_metric_solver'


def run(output,binary,label,steps):
    folder=output/label;folder.mkdir()
    baseline=json.loads((BASELINE/'run_manifest.json').read_text())
    for path,sha in baseline['inputs_sha256'].items():assert digest(path)==sha,path
    assert digest(baseline['stopping_table'])==baseline['stopping_table_sha256']
    command=baseline['command'].copy();command[0]=str(binary);command[1]=str(steps)
    for flag,value in (('--time',steps*.02),('--lx',steps*.02),('--output-dir',folder)):
        command[command.index(flag)+1]=str(value)
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
    for name in ('BFPN_AUDIT_STOPPING_DELTA','BFPN_FULL_METRIC_SINE_ANGLE_FILE','BFPN_PCG_REFERENCE'):
        env.pop(name,None)
    started=time.time()
    write(folder/'run_manifest.json',{**baseline,'command':command,'grid':{**baseline['grid'],'nx':steps},
        'binary_sha256':digest(binary),'source_patch_sha256':digest(output/'source.patch'),
        'runner_sha256':digest(__file__),'started_unix':started,
        'score_only_change':'q^-3/2=1 and sqrt(q)=1 only inside the diagnostic dose kernel; all angular nodes retained; same in-memory psi as original score'})
    write(folder/'status.json',{'complete':False,'started_unix':started})
    print(f'Starting {label}',flush=True)
    with (folder/'run.log').open('w') as log:
        process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',{'pid':process.pid});code=process.wait()
    assert code==0,f'Solver failed; see {folder}/run.log'
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    s=np.genfromtxt(folder/'small_angle_dose.csv',delimiter=',',names=True)
    b=np.genfromtxt(BASELINE/'dose_components_audit.csv',delimiter=',',names=True)[:steps]
    assert len(d)==len(s)==steps
    errors={k:float(np.max(abs(d[k]-b[k]))) for k in d.dtype.names}
    assert max(errors.values())<1e-10,errors
    assert all(np.isfinite(s[k]).all() for k in s.dtype.names)
    np.testing.assert_array_equal(s['depth_cm'],d['depth_cm'])
    np.testing.assert_allclose(s['primary_eq108']+s['secondary_eq109'],s['total_eq108_109'],rtol=0,atol=1e-12)
    a=np.loadtxt(folder/'energy_moments.txt');ref=np.loadtxt(BASELINE/'energy_moments.txt',max_rows=steps*500)
    np.testing.assert_array_equal(a,ref)
    audits=[dict(x.split('=',1) for x in line.split() if '=' in x)
            for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for a in audits:
        assert int(a['over_1e-9'])==0 and int(a['significant_breakdown'])==0 and int(a['significant_maxiter'])==0
        assert float(a['max_true_rel'])<1e-9
    write(folder/'status.json',{'complete':True,'seconds':time.time()-started,'steps':steps,
        'baseline_dose_column_max_absolute_errors':errors,'psi_energy_moments_identical':True,'pcg_audits':audits,
        'small_angle_dose_sha256':digest(folder/'small_angle_dose.csv')})
    print(f'Finished {label}: {time.time()-started:.1f}s',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(exist_ok=False)
    started=time.time();write(output/'status.json',{'complete':False,'phase':'build'})
    try:
        binary=prepare(output)
        for label,steps in (('smoke',10),('full',2000)):
            write(output/'status.json',{'complete':False,'phase':label})
            run(output,binary,label,steps)
        write(output/'status.json',{'complete':True,'phase':'runs_complete','seconds':time.time()-started})
    except BaseException as exc:
        write(output/'status.json',{'complete':False,'error':repr(exc)});raise


if __name__=='__main__':main()
