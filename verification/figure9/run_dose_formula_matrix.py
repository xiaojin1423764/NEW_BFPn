"""Water100/230 x angular11/21, original T, paired same-state dose."""
import argparse
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, SOURCE, digest, write
from verify_stopping_derivative import function

OUT=ROOT/'dose_formula_matrix_water'


def prepare():
    OUT.mkdir(exist_ok=True)
    source=OUT/'source'
    original=(SOURCE/'src/bfpm_solver.cu').read_text()
    text=original
    kernel=function(text,'__global__ void strictEnergyDepositionLaneKernel(')
    small=kernel.replace('strictEnergyDepositionLaneKernel','matrixSmallAngleDoseKernel',1)
    replacements={}
    for old in ['projectedSqrtQ((lane_start + lane) % NmuNom)',
                'projectedQMinusThreeHalves(angle_weight_index)']:
        assert old in small
        replacements[old]=small.count(old)
        small=small.replace(old,'1.0')
    assert 'projectedSqrtQ' not in small and 'projectedQMinusThreeHalves' not in small
    text=text.replace(kernel,kernel+'\n\n// Read-only same-state q=1 dose.\n'+small,1)
    a=text.index('        auto strict_idd = [&](')
    b=text.index('\n        double value = strict_idd(',a)
    small_lambda=text[a:b].replace('auto strict_idd =','auto matrix_small_idd =',1).replace(
        'strictEnergyDepositionLaneKernel<<<','matrixSmallAngleDoseKernel<<<')
    text=text[:b]+'\n'+small_lambda+text[b:]
    anchor='            static int audit_step = 0;'
    capture=r'''
            // All calls read the very same F/f_F/F1/f_F1 arrays as the full score.
            static int paired_step=0;
            static std::ofstream paired("small_angle_dose.csv");
            if(paired_step==0) paired<<"depth_cm,primary_eq108,secondary_eq109,total_eq108_109,primary_continuous\n";
            const double sap=matrix_small_idd(d_F.data(),d_f_F.data(),
                d_primary_S_s.data(),d_primary_sigma_c.data(),d_primary_T_c.data(),true,false,nullptr,false);
            const double sas=matrix_small_idd(d_F1.data(),d_f_F1.data(),
                d_S_s.data(),d_sigma_c.data(),d_T_c.data(),true,false,nullptr,false);
            const double sac=matrix_small_idd(d_F.data(),d_f_F.data(),
                d_primary_S_s.data(),d_primary_sigma_c.data(),d_primary_T_c.data(),false,false,nullptr,false);
            paired<<std::setprecision(17)<<(++paired_step)*grid.dt<<','<<sap<<','<<sas<<','<<sap+sas<<','<<sac<<'\n';
            if(!paired)throw std::runtime_error("Cannot write paired dose");
'''
    assert text.count(anchor)==1
    text=text.replace(anchor,capture+'\n'+anchor,1)
    if not source.exists():shutil.copytree(SOURCE,source)
    path=source/'src/bfpm_solver.cu'
    assert path.read_text() in (original,text),'Source changed; use new output directory'
    path.write_text(text)
    assert function(text,'__global__ void strictEnergyDepositionLaneKernel(')==kernel
    write(OUT/'static_score_validation.json',dict(full_kernel_identical=True,
        paired_kernel_only_geometry_changed=True,replacement_counts=replacements))
    # Stable patch hash across restarts: omit filesystem timestamps.
    patch=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),
        fromfile='original/src/bfpm_solver.cu',tofile='paired/src/bfpm_solver.cu'))
    assert patch;(OUT/'score_only.patch').write_text(patch)
    binary=OUT/'build/bfp_full_metric_solver'
    if not binary.exists():
        with (OUT/'build.log').open('w') as f:
            subprocess.run(['cmake','-S',str(ROOT),'-B',str(OUT/'build'),f'-DSOURCE={source}',
                '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],stdout=f,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['cmake','--build',str(OUT/'build'),'--target','bfp_full_metric_solver','-j','2'],
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    write(OUT/'experiment.json',dict(
        cases=['water230','water100'],angles=[11,21],T=['old'],steps=2000,ny=14,nz=14,ng=500,
        old_T='Original electronic straggling formula for both species',
        source_base=str(SOURCE),source_patch_sha256=digest(OUT/'score_only.patch'),
        score_change='In dose only: sqrt(q)->1 in energy operator and q^-3/2->1 in angular quadrature. Full-metric transport unchanged. Same in-memory state is read by both formulas.',
        timing='Old T only, per user correction; all depths remain2000.',
        source_note='230MeV independent secondary table reused at100MeV as in the referenced experiment; not newly fitted.'))
    return binary


def baseline(case,angle):
    if case=='water230':
        return ROOT/f'eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle{angle}/fluka_S'
    parent='full_metric_four_cases' if angle==11 else 'full_metric_four_cases_angle21'
    return ROOT/f'eq112_113_weak_reference_secondary/{parent}/{case}/pcg/fluka_S'


def command(binary,case,angle,t_kind,folder,steps,enabled=True,noangle=False):
    # Both energies use the validated optimized PCG build's numerical path.
    meta=json.loads((baseline('water230',angle)/'run_manifest.json').read_text())
    cmd=meta['command'].copy();cmd[0]=str(binary);cmd[1]=str(steps)
    length=40 if case=='water230' else 10
    for flag,value in [('--energy',case[5:]),('--time',length*steps/2000),
                       ('--lx',length*steps/2000),('--output-dir',folder)]:
        cmd[cmd.index(flag)+1]=str(value)
    if '--save-energy-moments' not in cmd:cmd+=['--save-energy-moments']
    assert t_kind=='old','Only original T is authorized for this experiment'
    if noangle:cmd+=['--no-angle']
    return cmd


def run(binary,case,angle,t_kind,steps=2000,control=None):
    folder=OUT/(control or f'{case}_angle{angle}_T_{t_kind}')
    folder.mkdir(exist_ok=True)
    cmd=command(binary,case,angle,t_kind,folder,steps,noangle=control=='axis_identity10')
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env['OPENBLAS_NUM_THREADS']='1'
    inputs={}
    for flag in ['--stopping-table','--primary-straggling-scale-table']:
        if flag in cmd:inputs[cmd[cmd.index(flag)+1]]=digest(cmd[cmd.index(flag)+1])
    for flag in ['--data','--secondary-data']:
        for p in Path(cmd[cmd.index(flag)+1]).glob('*.txt'):inputs[str(p)]=digest(p)
    manifest=dict(case=case,angle=angle,T=t_kind,steps=steps,command=cmd,
        inputs_sha256=inputs,binary_sha256=digest(binary),source_patch_sha256=digest(OUT/'score_only.patch'),
        same_state_scoring=True,environment={'OPENBLAS_NUM_THREADS':'1','BFPN_*':'cleared'},
        grid=dict(nx=steps,ny=14,nz=14,ng=500,nmu=angle,nom=angle))
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        assert json.loads((folder/'run_manifest.json').read_text())==manifest
        return
    assert not (folder/'small_angle_dose.csv').exists(),'Incomplete output requires new directory'
    write(folder/'run_manifest.json',manifest);write(folder/'status.json',dict(complete=False))
    start=time.monotonic();print('Start',folder.name,flush=True)
    with (folder/'run.log').open('w') as f:
        p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
        write(folder/'process.json',dict(pid=p.pid))
        p.wait();assert p.returncode==0,f'{folder}: solver failed'
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    s=np.genfromtxt(folder/'small_angle_dose.csv',delimiter=',',names=True)
    m=np.loadtxt(folder/'energy_moments.txt').reshape(steps,500,5)
    assert len(d)==len(s)==steps and np.isfinite(m).all()
    for a in [d,s]:assert all(np.isfinite(a[k]).all() for k in a.dtype.names)
    np.testing.assert_array_equal(d['depth_cm'],s['depth_cm'])
    np.testing.assert_allclose(s['primary_eq108']+s['secondary_eq109'],s['total_eq108_109'],atol=1e-11,rtol=0)
    audits=[dict(v.split('=',1) for v in line.split() if '=' in v) for line in
            (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    if control!='axis_identity10':assert len(audits)==2
    for a in audits:
        assert float(a['max_true_rel'])<1e-9
        assert all(int(a[k])==0 for k in ['over_1e-9','significant_breakdown','significant_maxiter'])
    regression={}
    ref=baseline(case,angle)
    if t_kind=='old' and control!='axis_identity10' and (ref/'dose_components_audit.csv').exists():
        b=np.genfromtxt(ref/'dose_components_audit.csv',delimiter=',',names=True)[:steps]
        regression['dose_max_abs']=max(float(abs(d[k]-b[k]).max()) for k in d.dtype.names)
        assert regression['dose_max_abs']<1e-8,regression
        if (ref/'energy_moments.txt').exists():
            b=np.loadtxt(ref/'energy_moments.txt',max_rows=steps*500).reshape(steps,500,5)
            regression['moments_max_abs']=float(abs(m-b).max())
            assert regression['moments_max_abs']<1e-9
    identity=None
    if control=='axis_identity10':
        # --no-angle disables diffusion, but the secondary source still emits
        # off-axis particles. Only the initially axial primary is an identity.
        pairs=[('primary_material','primary_eq108'),('primary_continuous','primary_continuous')]
        identity=max(float(abs(d[a]-s[b]).max()) for a,b in pairs)
        assert identity<1e-10
    write(folder/'status.json',dict(complete=True,seconds=time.monotonic()-start,pcg_audits=audits,
        regression=regression,axis_full_small_max_difference=identity,
        outputs_sha256={p.name:digest(p) for p in [folder/'dose_components_audit.csv',
            folder/'small_angle_dose.csv',folder/'energy_moments.txt']}))
    print('Finish',folder.name,'seconds',time.monotonic()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--controls-only',action='store_true')
    args=p.parse_args()
    binary=prepare()
    run(binary,'water230',11,'old',10,'baseline_regression10')
    run(binary,'water230',11,'old',10,'axis_identity10')
    if not args.controls_only:
        for t_kind in ['old']:
            for case in ['water230','water100']:
                for angle in [11,21]:run(binary,case,angle,t_kind)
        write(OUT/'status.json',dict(complete=True,full_runs=4,score_pairs=4,T='old'))
        subprocess.run([sys.executable,str(ROOT/'analyze_dose_formula_matrix.py')],check=True)
