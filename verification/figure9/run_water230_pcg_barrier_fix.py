"""Validate the isolated PCG scratch barrier on the requested Water230 grid."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from run_water230_requested_grid import finalize
from run_low_energy_stopping_audit import SOURCE, digest, write

HERE = Path(__file__).resolve().parent
AUDIT = HERE/'results/water230-instability-audit'
ORIGINAL = HERE/'results/water230-nx2000-ng1000-angle11-yz20'
BEFORE = ('double2 initial=pairSum(make_double2(rr,rz),sums);\n'
          '    double bnorm=blockSum(bb,sums);')
AFTER = ('double2 initial=pairSum(make_double2(rr,rz),sums);\n'
         '    // All warps must read both pairSum outputs before blockSum reuses sums[1].\n'
         '    __syncthreads();\n'
         '    double bnorm=blockSum(bb,sums);')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=2000)
    args=parser.parse_args()
    assert 0<args.steps<=2000
    folder=args.output.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    base=json.loads((ORIGINAL/'run_manifest.json').read_text())
    source=AUDIT/'source'
    # The sole source change is a synchronization barrier; coefficients and
    # discrete operators must match the original manifest byte for byte.
    for relative,sha in base['source_files_sha256'].items():
        assert digest(SOURCE/relative)==sha,relative
        if relative=='src/angle_diffusion.cu':
            original=(SOURCE/relative).read_text()
            assert original.count(BEFORE)==1
            assert (source/relative).read_text()==original.replace(BEFORE,AFTER)
        else:
            assert digest(source/relative)==sha,relative
    for path,sha in base['inputs_sha256'].items():
        assert digest(path)==sha,path
    assert digest(base['stopping_table'])==base['stopping_table_sha256']
    binary=AUDIT/'build/bfp_full_metric_solver'
    command=base['command'].copy()
    command[0]=str(binary)
    command[command.index('--output-dir')+1]=str(folder)
    if args.steps!=2000:
        command[command.index('--time')+1]=str(.02*args.steps)
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    started=time.time()
    write(folder/'run_manifest.json',{
        **base,'command':command,'binary_sha256':digest(binary),
        'source_files_sha256':{r:digest(source/r) for r in base['source_files_sha256']},
        'original_manifest_sha256':digest(ORIGINAL/'run_manifest.json'),
        'original_binary_sha256':base['binary_sha256'],
        'changed_source':'src/angle_diffusion.cu: barrier before scratch reuse',
        'runner_sha256':digest(__file__),'expected_steps':args.steps,
        'started_unix':started,
        'note':'Only PCG shared-memory synchronization changed. Same physical data, grid, energy/space/source equations and scoring as the failed run.',
    })
    state=dict(complete=False,phase='solver',driver_pid=os.getpid(),started_unix=started)
    write(folder/'status.json',state)
    try:
        with (folder/'run.log').open('w') as log:
            proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            state['solver_pid']=proc.pid;write(folder/'status.json',state)
            code=proc.wait()
        assert code==0,f'Solver exit code {code}'
        state.update(phase='verification');write(folder/'status.json',state)
        result=finalize(folder,args.steps)
        if args.steps==2000:
            # finalize already checks arrays, table interpolation, moments,
            # PCG convergence and the report's MAE/RMSE convention.
            data=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
            assert max(abs(data['secondary_material']))<1e6,'Secondary dose diverged'
            result.update(validation='All checks passed',pcg_barrier_fix=True)
            write(folder/'comparison.json',result)
            readme=folder/'README.md'
            readme.write_text(readme.read_text().replace(
                '沿用汇编第7页的长方体模型及原二进制；仅修改能群数和横向区间数。',
                '沿用汇编第7页的长方体模型；相对失败的2000/1000/11/20×20算例，仅补充PCG共享内存复用前的同步。'))
        state.update(complete=True,phase='complete',metrics=result.get('metrics'),
                     finished_unix=time.time(),seconds=time.time()-started)
        print(json.dumps(state,indent=2),flush=True)
    except BaseException as exc:
        state.update(phase='failed',error=repr(exc),seconds=time.time()-started)
        raise
    finally:
        write(folder/'status.json',state)


if __name__=='__main__':
    main()
