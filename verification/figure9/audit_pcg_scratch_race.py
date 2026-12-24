"""Reproduce and check the optimized PCG shared-memory reuse race."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from run_low_energy_stopping_audit import SOURCE, digest
from run_water230_pcg_barrier_fix import BEFORE, AFTER


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sanitizer',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    source=out/'source'
    if not source.exists():
        shutil.copytree(SOURCE,source)
    original=(SOURCE/'src/angle_diffusion.cu').read_text()
    assert original.count(BEFORE)==1
    fixed=original.replace(BEFORE,AFTER)
    fixed_path=source/'src/angle_diffusion.cu'
    if fixed_path.read_text()!=fixed:
        assert fixed_path.read_text()==original
        fixed_path.write_text(fixed)
    root=Path(__file__).resolve().parents[2]
    test=Path(__file__).with_name('test_pcg_shared_scratch.cu')
    includes=[f'-I{p}' for p in (root/'verification/figure9/venv/lib/python3.12/site-packages/nvidia').glob('*/include')]
    window='__syncthreads();return make_double2(scratch[0],scratch[1]);'
    assert original.count(window)==1
    # This delay changes scheduling only, deliberately exposing an allowed
    # execution order where warp 1 overwrites scratch[1] before warp 0 reads it.
    delayed='__syncthreads(); if(warp==0) __nanosleep(10000); return make_double2(scratch[0],scratch[1]);'
    results={}
    for mode,text in [('original',original),('barrier',fixed),
                      ('schedule_original',original.replace(window,delayed)),
                      ('schedule_barrier',fixed.replace(window,delayed))]:
        path=source/'src'/f'angle_diffusion_test_{mode}.cu';path.write_text(text)
        binary=out/f'test_pcg_{mode}'
        command=['/usr/local/cuda/bin/nvcc','-std=c++17','-O3','-lineinfo','-arch=sm_120',
                 *includes,f'-DPCG_SOURCE="{path}"',str(test),'-o',str(binary)]
        subprocess.run(command,check=True)
        run=subprocess.run([str(binary)],text=True,capture_output=True)
        (out/f'{mode}.log').write_text(run.stdout+run.stderr+f'Exit code: {run.returncode}\n')
        results[mode]={'returncode':run.returncode,'stdout':run.stdout,
                       'source_sha256':digest(path),'binary_sha256':digest(binary)}
        print(mode,run.returncode,run.stdout.strip(),flush=True)
    assert results['barrier']['returncode']==0
    assert results['schedule_original']['returncode']!=0
    assert results['schedule_barrier']['returncode']==0
    for mode in ('original','barrier'):
        command=[str(args.sanitizer.resolve()),'--tool','racecheck',
                 '--racecheck-report','analysis','--error-exitcode','66',str(out/f'test_pcg_{mode}')]
        run=subprocess.run(command,text=True,capture_output=True)
        log=run.stdout+run.stderr
        (out/f'racecheck-{mode}.log').write_text(log)
        results[f'racecheck_{mode}']={'returncode':run.returncode,'log':log}
        if mode=='original':
            assert run.returncode==66 and 'pairSum' in log and 'blockSum' in log
        else:
            assert run.returncode==0 and '0 hazards displayed' in log
    (out/'pcg_race_summary.json').write_text(json.dumps({
        'original_source_sha256':digest(SOURCE/'src/angle_diffusion.cu'),
        'regression_source_sha256':digest(test),
        'mechanism':'pairSum returns scratch[1], while warp 1 of subsequent blockSum overwrites it without an intervening block barrier; PCG initial rho can be corrupted.',
        'stress_method':'10 microsecond warp-0 delay to expose a legal thread schedule; not an assertion about the recorded run scheduling.',
        'results':results,
    },indent=2)+'\n')


if __name__=='__main__':
    main()
