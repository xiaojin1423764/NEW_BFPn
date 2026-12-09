"""Validate optimized full-metric PCG, fill water11 histories, run water41, Eq.25."""
import json,os,subprocess,time
from pathlib import Path
import numpy as np
from run_full_metric_case import digest,finalize
from run_water230_galerkin_41 import write,compare

ROOT=Path(__file__).resolve().parent
PARENT=ROOT/'eq112_113_weak_reference_secondary'
BASE=PARENT/'water230_pcg_psi_order'
OLD=PARENT/'pcg_galerkin_bone_water230_moments'
SOLVER=ROOT/'build-water230-pcg-optimized/bfp_full_metric_solver'
REFERENCE=OLD/'reproducibility/pcg/bfp_full_metric_solver'
REF21=OLD/'water230/pcg/angle21/fluka_S'
STATUS=BASE/'status.json'
CASE='water230'


def run(n,steps,label,optimized=True):
    output=BASE/label
    if output.exists():
        st=json.loads((output/'status.json').read_text());assert st['complete'],output
        assert digest(output/'energy_moments.txt')==st['moments_sha256']
        return output,st
    baseline=json.loads((REF21/'run_manifest.json').read_text())
    for file,sha in baseline['inputs_sha256'].items():assert digest(file)==sha,file
    table=Path(baseline['stopping_table']);assert digest(table)==baseline['stopping_table_sha256']
    binary=SOLVER if optimized else REFERENCE
    source=BASE/'source' if optimized else OLD/'reproducibility/pcg/source'
    command=baseline['command'].copy();command[0]=str(binary);command[1]=str(steps)
    for flag,val in (('--nmu',n),('--nom',n),('--time',steps*.02),('--lx',steps*.02),('--output-dir',output)):
        command[command.index(flag)+1]=str(val)
    output.mkdir(parents=True)
    start=time.time()
    manifest={**baseline,'command':command,'started_unix':start,'grid':dict(nx=steps,ny=14,nz=14,ng=500,nmu=n,nom=n),
        'binary_sha256':digest(binary),'operator':None,'operator_sha256':None,'operator_metadata':{},
        'source_files_sha256':{str(p.relative_to(source)):digest(p) for p in sorted(source.rglob('*')) if p.is_file()},
        'pcg':{'tolerance':1e-10,'max_iterations':200,'preconditioner':'unchanged Jacobi','absolute_breakdown_floor':0.,
            'true_residual_audit':'all significant RHS; recompute b-Ax independently'},
        'optimization':'multi-node CUDA threads, transposed stencil, fused reductions; coalesced energy/MUSCL and separated source' if optimized else 'original reference',
        'runner_sha256':digest(Path(__file__))}
    write(output/'run_manifest.json',manifest);write(output/'status.json',{'complete':False,'started_unix':start})
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1';env.pop('BFPN_FULL_METRIC_SINE_ANGLE_FILE',None);env.pop('BFPN_PCG_REFERENCE',None)
    with (output/'run.log').open('w') as log:
        process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(output/'process.json',{'pid':process.pid,'started_unix':start})
        result=process.wait()
    assert result==0,f'Solver failed: {output}/run.log ({result})'
    a=np.loadtxt(output/'energy_moments.txt').reshape(steps,500,5)
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a[:,:,0],np.broadcast_to(np.arange(1,steps+1)[:,None],(steps,500)))
    np.testing.assert_array_equal(a[:,:,2],np.broadcast_to(np.arange(500),(steps,500)))
    np.testing.assert_allclose(a[:,0,1],np.arange(1,steps+1)*.02,rtol=0,atol=1e-12)
    finalize(CASE,'pcg',output,steps,.02,table,start,n)
    audit=json.loads((output/'pcg_audit.json').read_text())
    for row in audit:
        assert int(row['over_1e-9'])==0 and int(row['significant_breakdown'])==0 and int(row['significant_maxiter'])==0
    st=json.loads((output/'status.json').read_text())
    st.update(moments_rows=steps*500,moments_sha256=digest(output/'energy_moments.txt'))
    write(output/'status.json',st)
    print(label,st,flush=True)
    return output,st


def main():
    state={'complete':False,'phase':'validation','started_unix':time.time(),'current':None}
    write(STATUS,state)
    try:
        assert json.loads((BASE/'kernel_validation/validation.json').read_text())['complete']
        checks={}
        for n in (11,21):
            state['current']=f'validate{n}_100';write(STATUS,state)
            ref,old=run(n,100,f'validation/reference{n}_100',False)
            actual,new=run(n,100,f'validation/optimized{n}_100')
            checks[str(n)]={'comparison':compare(ref,actual,100),'reference_seconds':old['seconds'],'optimized_seconds':new['seconds']}
            if n==21:checks[str(n)]['existing_full_prefix']=compare(REF21,actual,100)
            write(BASE/'validation.json',checks)
        state['current']='angle41_smoke10';write(STATUS,state)
        smoke,st=run(41,10,'validation/angle41_smoke10')
        checks['41_smoke']={'status':st,'note':'kernel independently verified against CPU sparse-direct solve; no old41 implementation'}
        write(BASE/'validation.json',checks)
        # Preserve the existing complete PCG21 run as an explicit linked reference.
        ref21_status=json.loads((REF21/'status.json').read_text())
        assert ref21_status['complete'] and digest(REF21/'energy_moments.txt')==ref21_status['moments_sha256']
        (BASE/'angle21').mkdir(exist_ok=True)
        target=BASE/'angle21/fluka_S'
        if not target.exists():target.symlink_to(REF21,target_is_directory=True)
        state.update(phase='production',current='angle11/fluka_S');write(STATUS,state)
        run(11,2000,'angle11/fluka_S')
        state.update(current='angle41/fluka_S');write(STATUS,state)
        run(41,2000,'angle41/fluka_S')
        state.update(phase='analysis',current='eq25');write(STATUS,state)
        subprocess.run([str(ROOT/'venv/bin/python'),str(ROOT/'analyze_water230_pcg_eq25.py')],check=True)
        state.update(complete=True,phase='complete',current=None,seconds=time.time()-state['started_unix'])
    except BaseException as exc:state.update(phase='failed',error=repr(exc));raise
    finally:write(STATUS,state)

if __name__=='__main__':main()
