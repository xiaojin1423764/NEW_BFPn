"""Validate coalesced energy/MUSCL and separated weak source, then replace water41 run."""
import json,os,signal,subprocess,time
from pathlib import Path
import numpy as np
from run_water230_galerkin_41 import OUT,OPT as PREVIOUS,write,compare
from run_full_metric_case import digest,finalize

ROOT=Path(__file__).resolve().parent
BASE=OUT/'energy_spatial_optimization'
SOLVER=ROOT/'build-energy-spatial-optimized/bfp_full_metric_solver'
SOURCE=BASE/'source'
STATUS=BASE/'status.json'


def run(n,steps,lateral,label,optimized=True):
    output=BASE/label if label!='production' else OUT/'angle41/fluka_S'
    if output.exists():
        result=json.loads((output/'status.json').read_text())
        assert result['complete'],f'Incomplete output: {output}'
        return output,result
    ref=PREVIOUS/(f'parity{n}_100' if n!=41 else 'angle41_parity_smoke10')
    old=json.loads((ref/'run_manifest.json').read_text())
    for file,sha in old['inputs_sha256'].items():assert digest(file)==sha,file
    table=Path(old['stopping_table']);assert digest(table)==old['stopping_table_sha256']
    binary=SOLVER if optimized else PREVIOUS/'bfp_full_metric_solver'
    src=SOURCE if optimized else OUT/'optimized_source'
    cmd=old['command'].copy();cmd[0]=str(binary);cmd[1]=str(steps)
    for key,value in (('--ny',lateral),('--nz',lateral),('--time',steps*.02),('--lx',steps*.02),('--output-dir',output)):
        cmd[cmd.index(key)+1]=str(value)
    output.mkdir(parents=True)
    start=time.time()
    write(output/'run_manifest.json',{**old,'command':cmd,'grid':{**old['grid'],'nx':steps,'ny':lateral,'nz':lateral},
        'started_unix':start,'binary_sha256':digest(binary),
        'source_files_sha256':{str(p.relative_to(src)):digest(p) for p in sorted(src.rglob('*')) if p.is_file()},
        'optimization':'coalesced energy factors and recurrence; fused coalesced MUSCL; separable exact weak source' if optimized else 'previous validated angle parity solver',
        'runner_sha256':digest(Path(__file__))})
    write(output/'status.json',{'complete':False,'started_unix':start})
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',BFPN_FULL_METRIC_SINE_ANGLE_FILE=old['operator'],
        BFPN_FULL_METRIC_SINE_DT='.02',BFPN_FULL_METRIC_SINE_DENSITY='1')
    with (output/'run.log').open('w') as log:
        process=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(output/'process.json',{'pid':process.pid,'started_unix':start})
        result=process.wait()
    assert result==0,f'Solver failed: {output}/run.log, code {result}'
    a=np.loadtxt(output/'energy_moments.txt').reshape(steps,500,5)
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a[:,:,2],np.broadcast_to(np.arange(500),(steps,500)))
    np.testing.assert_allclose(a[:,0,1],np.arange(1,steps+1)*.02,rtol=0,atol=1e-12)
    finalize('water230','galerkin',output,steps,.02,table,start,n)
    status=json.loads((output/'status.json').read_text())
    status.update(moments_rows=steps*500,moments_sha256=digest(output/'energy_moments.txt'))
    write(output/'status.json',status)
    print(label,status,flush=True)
    return output,status


def small_validation():
    old,_=run(11,10,8,'angle11_ny8_reference10',False)
    new,_=run(11,10,8,'angle11_ny8_candidate10')
    report=compare(old,new,10)
    write(BASE/'small_validation.json',report)
    return report


def main():
    state={'complete':False,'phase':'integration_validation','started_unix':time.time()}
    write(STATUS,state)
    try:
        checks={}
        for n in (11,21):
            state['current']=f'angle{n}_100';write(STATUS,state)
            output,result=run(n,100,14,f'angle{n}_100')
            checks[str(n)]={'comparison_to_previous':compare(PREVIOUS/f'parity{n}_100',output,100),
                'comparison_to_original':compare(PREVIOUS/f'reference{n}_100',output,100),
                'yesterday_prefix':compare(OUT/f'angle{n}/fluka_S',output,100),'seconds':result['seconds']}
            write(BASE/'validation.json',checks)
        state['current']='angle41_10';write(STATUS,state)
        output,result=run(41,10,14,'angle41_smoke10')
        checks['41']={'comparison_to_previous':compare(PREVIOUS/'angle41_parity_smoke10',output,10),
            'comparison_to_full_spectral':compare(PREVIOUS/'angle41_smoke10',output,10),'seconds':result['seconds']}
        write(BASE/'validation.json',checks)
        state.update(phase='production',current='angle41/fluka_S');write(STATUS,state)
        run(41,2000,14,'production')
        state.update(complete=True,phase='complete',current=None,seconds=time.time()-state['started_unix'])
    except BaseException as exc:state.update(phase='failed',error=repr(exc));raise
    finally:write(STATUS,state)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--small-validation',action='store_true')
    args=p.parse_args()
    if args.small_validation:small_validation()
    else:main()
