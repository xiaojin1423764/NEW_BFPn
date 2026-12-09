"""Capture physical P1 moments for depth/energy peak diagnostics, without operator edits."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, SOURCE, EXTRA, CAPTURE, digest, write
from run_water230_depth_energy_order import DEFAULT_OUTPUT

OUT = DEFAULT_OUTPUT/'peak_energy_audit'


def main():
    OUT.mkdir(exist_ok=True)
    source=OUT/'source'
    if not source.exists():
        shutil.copytree(SOURCE,source)
        path=source/'src/bfpm_solver.cu'; text=path.read_text()
        anchor='__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator('
        assert text.count(anchor)==1
        # Reuse only the read-only reduction kernel, no constant or operator correction.
        kernel=EXTRA[EXTRA.index('__global__ void auditPhysicalStoppingMoments'):]
        text=text.replace(anchor,kernel+'\n'+anchor,1)
        anchor='            static int audit_step = 0;'
        assert text.count(anchor)==1
        text=text.replace(anchor,CAPTURE+'\n'+anchor,1)
        path.write_text(text)
        diff=subprocess.run(['diff','-u',str(SOURCE/'src/bfpm_solver.cu'),str(path)],capture_output=True,text=True)
        assert diff.returncode==1
        (OUT/'source.patch').write_text(diff.stdout)
    build=OUT/'build'
    with (OUT/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}',
                        '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    binary=build/'bfp_full_metric_solver'
    reused=OUT/'nx2000_ng500'
    if not reused.exists():
        reused.symlink_to(ROOT/'low_energy_stopping_water230_angle11/baseline_capture',target_is_directory=True)
    for nx,ng in ((1000,500),(500,500),(500,1000)):
        folder=OUT/f'nx{nx}_ng{ng}'
        if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
            continue
        folder.mkdir(exist_ok=True)
        reference=DEFAULT_OUTPUT/f'nx{nx}_ng{ng}'
        manifest=json.loads((reference/'run_manifest.json').read_text())
        for path,sha in manifest['inputs_sha256'].items():assert digest(path)==sha
        assert digest(manifest['stopping_table'])==manifest['stopping_table_sha256']
        command=manifest['command'].copy();command[0]=str(binary)
        command[command.index('--output-dir')+1]=str(folder)
        env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
        for name in ('BFPN_AUDIT_STOPPING_DELTA','BFPN_FULL_METRIC_SINE_ANGLE_FILE','BFPN_PCG_REFERENCE'):
            env.pop(name,None)
        write(folder/'run_manifest.json',{**manifest,'command':command,'binary_sha256':digest(binary),
              'source_patch_sha256':digest(OUT/'source.patch'),'capture':'q^-1 weighted P1 moments; no operator edits'})
        started=time.time();write(folder/'status.json',{'complete':False,'started_unix':started})
        write(OUT/'status.json',{'complete':False,'current':[nx,ng]})
        print(f'Start Nx={nx} Ng={ng}',flush=True)
        with (folder/'run.log').open('w') as log:
            proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            write(folder/'process.json',{'pid':proc.pid})
            assert proc.wait()==0
        d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        r=np.genfromtxt(reference/'dose_components_audit.csv',delimiter=',',names=True)
        errors={k:float(max(abs(d[k]-r[k]))) for k in d.dtype.names}
        assert len(d)==nx and max(errors.values())<1e-10,errors
        moments=np.fromfile(folder/'physical_stopping_moments.bin').reshape(nx,ng,4)
        assert np.isfinite(moments).all()
        audits=[dict(x.split('=',1) for x in line.split() if '=' in x)
                for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
        assert len(audits)==2
        for a in audits:
            assert int(a['over_1e-9'])==int(a['significant_breakdown'])==int(a['significant_maxiter'])==0
            assert float(a['max_true_rel'])<1e-9
        write(folder/'status.json',{'complete':True,'seconds':time.time()-started,
            'baseline_column_errors':errors,'moments_sha256':digest(folder/'physical_stopping_moments.bin'),'pcg_audits':audits})
        print(f'Finished Nx={nx} Ng={ng}: {time.time()-started:.1f}s',flush=True)
    write(OUT/'status.json',{'complete':True})


if __name__=='__main__':main()
