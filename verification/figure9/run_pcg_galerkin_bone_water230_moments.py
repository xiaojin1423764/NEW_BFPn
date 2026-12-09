"""Background sequential water230 full-metric Galerkin 11/21 with Eq.25 moments."""
import json,os,shutil,subprocess,time
from pathlib import Path
import numpy as np
from run_full_metric_case import ROOT, BASE, TABLES, digest, finalize
from analyze_full_metric_cases import folder

OUT=ROOT/'eq112_113_weak_reference_secondary/pcg_galerkin_bone_water230_moments'

def run(case,method,n,smoke=False):
    material='water' if case.startswith('water') else 'bone'
    dt=.005 if case.endswith('100') else .02
    density=1. if material=='water' else 1.757
    SOURCE=Path('/tmp/new-bfpn-pcg-moments-source' if method=='pcg' else '/tmp/new-bfpn-full-metric-sine-moments-source')
    SOLVER=ROOT/('build-pcg-moments' if method=='pcg' else 'build-full-metric-sine-moments')/'bfp_full_metric_solver'
    output=OUT/case/method/f'angle{n}'/('smoke' if smoke else 'fluka_S')
    output.mkdir(parents=True,exist_ok=False)
    original=folder(case,method,11)/'run_manifest.json'
    baseline=json.loads(original.read_text())
    table,expected=TABLES[material];assert digest(table)==expected
    operator_base=BASE if n==11 else BASE.with_name('full_metric_four_cases_angle21')
    operator=operator_base/f'operators/{case}_n{n}_full_metric.bin'
    if case=='bone230' and n==11:
        operator=BASE.parent/'full_metric_sine_bone230/operators/bone230_n11_full_metric.bin'
    info=json.loads(operator.with_suffix('.json').read_text()) if method=='galerkin' else {}
    if info:assert info['n']==n and info['dt_cm']==dt and info['density_g_per_cm3']==density and info['small_angle_approximation'] is False
    steps=10 if smoke else 2000
    command=baseline['command'].copy();command[0]=str(SOLVER);command[1]=str(steps)
    for flag,value in (('--nmu',n),('--nom',n),('--time',steps*dt),('--lx',steps*dt),('--output-dir',output)):
        command[command.index(flag)+1]=str(value)
    command+=['--save-energy-moments']
    for file,sha in baseline['inputs_sha256'].items():assert digest(file)==sha,file
    # Every source difference is confined to the diagnostic reduction/writer patch.
    for file,sha in baseline['source_files_sha256'].items():
        if file!='src/bfpm_solver.cu' and not (method=='galerkin' and case=='bone230' and 'angle_diffusion' in file):assert digest(SOURCE/file)==sha,file
    started=time.time()
    manifest={**baseline,'command':command,'started_unix':started,
        'grid':{'nx':steps,'ny':14,'nz':14,'ng':500,'nmu':n,'nom':n},
        'binary_sha256':digest(SOLVER),'operator':str(operator) if info else None,'operator_sha256':digest(operator) if info else None,
        'operator_metadata':info,'source_files_sha256':{str(p.relative_to(SOURCE)):digest(p) for sub in ('src','include') for p in sorted((SOURCE/sub).rglob('*')) if p.is_file() and p.suffix in ('.cu','.cuh','.h','.hpp')},
        'moment_definition':'primary+secondary DG coefficients integrated in dy dz du dv; trapezoidal yz, uniform angular weights, no angular Jacobian, no clipping, no normalization',
        'moment_columns':['step','x_cm','g','psi1_integral','psi2_integral'],
        'diagnostic_patch_sha256':digest(ROOT/'full_metric_sine_moments.patch')}
    (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'status.json').write_text(json.dumps({'complete':False,'started_unix':started}))
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
    env.pop('BFPN_FULL_METRIC_SINE_ANGLE_FILE',None)
    if info:env.update(BFPN_FULL_METRIC_SINE_ANGLE_FILE=str(operator),BFPN_FULL_METRIC_SINE_DT=str(dt),BFPN_FULL_METRIC_SINE_DENSITY=str(density))
    with (output/'run.log').open('w') as f:result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'Solver failed {output}: {result.returncode}')
    values=np.loadtxt(output/'energy_moments.txt')
    assert values.shape==(steps*500,5) and np.isfinite(values).all()
    values=values.reshape(steps,500,5)
    np.testing.assert_array_equal(values[:,:,2],np.broadcast_to(np.arange(500),(steps,500)))
    np.testing.assert_allclose(values[:,0,1],np.arange(1,steps+1)*dt,rtol=0,atol=1e-12)
    finalize(case,method,output,steps,dt,table,started,n)
    status=json.loads((output/'status.json').read_text())
    status.update(moments_rows=steps*500,moments_sha256=digest(output/'energy_moments.txt'))
    (output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    if smoke:
        # Saving diagnostics must not change existing IDD results.
        previous=operator_base/case/method/'smoke/dose_components_audit.csv'
        if previous.exists():
            a=np.genfromtxt(previous,delimiter=',',names=True);b=np.genfromtxt(output/'dose_components_audit.csv',delimiter=',',names=True)
            for name in a.dtype.names:np.testing.assert_allclose(a[name],b[name],rtol=1e-12,atol=1e-12)
    print(json.dumps({'case':case,'method':method,'angle':n,'smoke':smoke,**status}),flush=True)



JOBS=[('water230','pcg',21)]+[(case,method,n) for case in ('bone100','bone230') for n in (11,21) for method in ('pcg','galerkin')]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    state={'complete':False,'completed':[],'jobs':JOBS,'started_unix':time.time()}
    target=OUT/'batch_status.json'
    for method,source,build in (('pcg','/tmp/new-bfpn-pcg-moments-source','build-pcg-moments'),('galerkin','/tmp/new-bfpn-full-metric-sine-moments-source','build-full-metric-sine-moments')):
        dst=OUT/'reproducibility'/method
        dst.mkdir(parents=True,exist_ok=True)
        if not (dst/'source').exists():shutil.copytree(source,dst/'source')
        if not (dst/'bfp_full_metric_solver').exists():shutil.copy2(ROOT/build/'bfp_full_metric_solver',dst/'bfp_full_metric_solver')
    try:
        for smoke in (True,False):
            for case,method,n in JOBS:
                state['current']=f'{case}/{method}/angle{n}/'+('smoke' if smoke else 'fluka_S')
                target.write_text(json.dumps(state,indent=2)+'\n')
                run(case,method,n,smoke)
                state['completed'].append(state['current'])
        state.update(complete=True,current=None,seconds=time.time()-state['started_unix'])
    except BaseException as exc:
        state['error']=repr(exc);raise
    finally:target.write_text(json.dumps(state,indent=2)+'\n')

if __name__=='__main__':main()
