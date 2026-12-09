"""Theory-only coefficient diagnostics, unchanged equation and no IDD fitting."""
import json
import os
import shutil
import subprocess
import time

import numpy as np

from analyze_local_coefficient_audit import relativistic_variance_ratio
from run_low_energy_stopping_audit import ROOT, write, digest

OUT=ROOT/'local_coefficient_audit/pcg_controls'
BASE=ROOT/'original_equation_input_audit/pooled_g20_min11'
SOURCE=ROOT/'water230_nonuniform_primary_verified/source'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    table=OUT/'free_electron_relativistic_T.csv'
    e=np.linspace(1,260,10001)
    np.savetxt(table,np.column_stack((e,relativistic_variance_ratio(e))),delimiter=',',
               header='energy_MeV,scale',fmt='%.17g')
    source=OUT/'source'
    if not source.exists():
        shutil.copytree(SOURCE,source)
        p=source/'src/bfpm_solver.cu'
        text=p.read_text()
        old='                   * reduced_mass * velocity * velocity);'
        new='                   * (std::getenv("BFPN_COULOMB_LAB_MOMENTUM") ? momentum * velocity : reduced_mass * velocity * velocity));'
        assert text.count(old)==1
        p.write_text(text.replace(old,new))
        diff=subprocess.run(['diff','-u',str(SOURCE/'src/bfpm_solver.cu'),str(p)],text=True,capture_output=True)
        assert diff.returncode==1
        (OUT/'lab_momentum.patch').write_text(diff.stdout)
    binary=OUT/'build/bfp_full_metric_solver'
    if not binary.exists():
        with (OUT/'build.log').open('w') as log:
            subprocess.run(['cmake','-S',str(ROOT),'-B',str(OUT/'build'),f'-DSOURCE={source}',
                '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['cmake','--build',str(OUT/'build'),'--target','bfp_full_metric_solver','-j','2'],
                stdout=log,stderr=subprocess.STDOUT,check=True)
    write(OUT/'theory_manifest.json',{
        'base_source_sha256':digest(SOURCE/'src/bfpm_solver.cu'),
        'patched_source_sha256':digest(source/'src/bfpm_solver.cu'),
        'T_table_sha256':digest(table),
        'T_policy':'Multiply old T by the free-electron relativistic variance ratio, finite Wmax; retain old binding approximation. No FLUKA/IDD values used in table.',
        'angle_policy':'Opt-in lab Coulomb denominator p*v replaces mu*v*v; screening unchanged. Candidate approximation, not full nuclear/Coulomb interference correction.',
        'scope':'Original primary equation, independently measured sigma, same S. No elastic jump or fitted IDD multipliers.'})
    return binary,table


def run(binary,table,label,rel_t=False,lab_angle=False,steps=2000,angle=41,regression=False,absolute_t=False):
    folder=OUT/label;folder.mkdir(exist_ok=True)
    template=json.loads((BASE/'run_manifest.json').read_text())
    cmd=template['command'].copy();cmd[0]=str(binary);cmd[1]=str(steps)
    # --paper-strict rejects every coefficient-table diagnostic. Preserve
    # all its numerical choices explicitly while allowing this theory table.
    cmd.remove('--paper-strict')
    cmd+=['--paper-sipg-penalty']
    cmd[cmd.index('--output-dir')+1]=str(folder)
    for flag in ['--nmu','--nom']:
        cmd[cmd.index(flag)+1]=str(angle)
    if rel_t:
        cmd+=['--primary-straggling-absolute-table' if absolute_t else '--primary-straggling-scale-table',str(table)]
    if regression:
        cmd[cmd.index('--time')+1]='.2'
        cmd[cmd.index('--lx')+1]='.2'
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',BFPN_ANGLE_MESH_ALPHA='3',BFPN_FULL_MODEL_CAPTURE='1')
    if lab_angle:
        env['BFPN_COULOMB_LAB_MOMENTUM']='1'
    manifest={'command':cmd,'environment':{k:v for k,v in env.items() if k.startswith('BFPN_')},
        'binary_sha256':digest(binary),'T_table_sha256':digest(table) if rel_t else None,
        'base_manifest_sha256':digest(BASE/'run_manifest.json'),'theory_only':True}
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        assert json.loads((folder/'run_manifest.json').read_text())==manifest, 'Changed configuration requires a new output directory'
        return
    write(folder/'run_manifest.json',manifest)
    write(folder/'status.json',{'complete':False})
    print('Start',label,flush=True);start=time.monotonic()
    with (folder/'run.log').open('w') as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    a=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(a)==steps and all(np.isfinite(a[k]).all() for k in a.dtype.names)
    audits=[dict(v.split('=',1) for v in line.split() if '=' in v)
            for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for v in audits:
        assert float(v['max_true_rel'])<1e-9
        assert all(int(v[k])==0 for k in ['over_1e-9','significant_breakdown','significant_maxiter'])
    delta=None
    if regression:
        b=np.genfromtxt(BASE/'dose_components_audit.csv',delimiter=',',names=True)
        delta=max(float(np.max(np.abs(a[k]-b[k][:steps]))) for k in a.dtype.names)
        assert delta<1e-10
    write(folder/'status.json',{'complete':True,'seconds':time.monotonic()-start,
                               'pcg_audits':audits,'off_regression_max_absolute':delta})
    print('Finish',label,flush=True)


def main():
    binary,table=prepare()
    run(binary,table,'off_explicit_paper_regression',steps=10,regression=True)
    original=json.loads((BASE/'run_manifest.json').read_text())['command'][0]
    run(original,table,'rel_T',rel_t=True)
    run(binary,table,'lab_angle',lab_angle=True)
    run(binary,table,'rel_T_lab_angle',rel_t=True,lab_angle=True)
    run(original,table,'rel_T_nx4000',rel_t=True,steps=4000)
    run(original,table,'rel_T_angle61',rel_t=True,angle=61)
    run(binary,table,'rel_T_lab_angle_nx4000',rel_t=True,lab_angle=True,steps=4000)


if __name__=='__main__':
    main()
