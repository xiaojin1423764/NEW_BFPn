"""Background sequential water230 full-metric Galerkin 11/21 with Eq.25 moments."""
import json,os,shutil,subprocess,time
from pathlib import Path
import numpy as np
from run_full_metric_case import ROOT, BASE, TABLES, digest, finalize

OUT=ROOT/'eq112_113_weak_reference_secondary/water230_galerkin_psi_order'
SOURCE=Path('/tmp/new-bfpn-full-metric-sine-moments-source')
SOLVER=ROOT/'build-full-metric-sine-moments/bfp_full_metric_solver'


def run(n,smoke=False):
    output=OUT/f'angle{n}'/('smoke' if smoke else 'fluka_S')
    output.mkdir(parents=True,exist_ok=False)
    original=BASE/'water230/galerkin/fluka_S/run_manifest.json'
    baseline=json.loads(original.read_text())
    table,expected=TABLES['water'];assert digest(table)==expected
    operator_base=BASE if n==11 else BASE.with_name('full_metric_four_cases_angle21')
    operator=operator_base/f'operators/water230_n{n}_full_metric.bin'
    info=json.loads(operator.with_suffix('.json').read_text())
    assert info['n']==n and info['dt_cm']==.02 and info['density_g_per_cm3']==1. and info['small_angle_approximation'] is False
    steps=10 if smoke else 2000
    command=baseline['command'].copy();command[0]=str(SOLVER);command[1]=str(steps)
    for flag,value in (('--nmu',n),('--nom',n),('--time',steps*.02),('--lx',steps*.02),('--output-dir',output)):
        command[command.index(flag)+1]=str(value)
    command+=['--save-energy-moments']
    for file,sha in baseline['inputs_sha256'].items():assert digest(file)==sha,file
    # Every source difference is confined to the diagnostic reduction/writer patch.
    for file,sha in baseline['source_files_sha256'].items():
        if file!='src/bfpm_solver.cu':assert digest(SOURCE/file)==sha,file
    started=time.time()
    manifest={**baseline,'command':command,'started_unix':started,
        'grid':{**baseline['grid'],'nx':steps,'nmu':n,'nom':n},
        'binary_sha256':digest(SOLVER),'operator':str(operator),'operator_sha256':digest(operator),
        'operator_metadata':info,'source_files_sha256':{str(p.relative_to(SOURCE)):digest(p) for sub in ('src','include') for p in sorted((SOURCE/sub).rglob('*')) if p.is_file() and p.suffix in ('.cu','.cuh','.h','.hpp')},
        'moment_definition':'primary+secondary DG coefficients integrated in dy dz du dv; trapezoidal yz, uniform angular weights, no angular Jacobian, no clipping, no normalization',
        'moment_columns':['step','x_cm','g','psi1_integral','psi2_integral'],
        'diagnostic_patch_sha256':digest(ROOT/'full_metric_sine_moments.patch')}
    (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'status.json').write_text(json.dumps({'complete':False,'started_unix':started}))
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',BFPN_FULL_METRIC_SINE_ANGLE_FILE=str(operator),BFPN_FULL_METRIC_SINE_DT='.02',BFPN_FULL_METRIC_SINE_DENSITY='1')
    with (output/'run.log').open('w') as f:result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'Solver failed {output}: {result.returncode}')
    values=np.loadtxt(output/'energy_moments.txt')
    assert values.shape==(steps*500,5) and np.isfinite(values).all()
    values=values.reshape(steps,500,5)
    np.testing.assert_array_equal(values[:,:,2],np.broadcast_to(np.arange(500),(steps,500)))
    np.testing.assert_allclose(values[:,0,1],np.arange(1,steps+1)*.02,rtol=0,atol=1e-12)
    finalize('water230','galerkin',output,steps,.02,table,started,n)
    status=json.loads((output/'status.json').read_text())
    status.update(moments_rows=steps*500,moments_sha256=digest(output/'energy_moments.txt'))
    (output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    if smoke:
        # Saving diagnostics must not change existing IDD results.
        previous=operator_base/'water230/galerkin/smoke/dose_components_audit.csv'
        if previous.exists():
            a=np.genfromtxt(previous,delimiter=',',names=True);b=np.genfromtxt(output/'dose_components_audit.csv',delimiter=',',names=True)
            for name in a.dtype.names:np.testing.assert_allclose(a[name],b[name],rtol=1e-12,atol=1e-12)
    print(json.dumps({'angle':n,'smoke':smoke,**status}),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'batch_status.json'
    state={'complete':False,'completed':[],'started_unix':time.time()}
    # Preserve exact patched sources and the executable in persistent storage.
    if not (OUT/'source').exists():shutil.copytree(SOURCE,OUT/'source')
    if not (OUT/'bfp_full_metric_solver').exists():shutil.copy2(SOLVER,OUT/'bfp_full_metric_solver')
    try:
        for smoke in (True,False):
            for n in (11,21):
                state['current']=f'angle{n}/'+('smoke' if smoke else 'fluka_S')
                target.write_text(json.dumps(state,indent=2)+'\n')
                run(n,smoke)
                state['completed'].append(state['current'])
        state.update(complete=True,current=None,seconds=time.time()-state['started_unix'])
    except BaseException as exc:
        state['error']=repr(exc);raise
    finally:target.write_text(json.dumps(state,indent=2)+'\n')

if __name__=='__main__':main()
