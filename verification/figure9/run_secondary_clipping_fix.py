"""Make --no-spatial-clipping apply to secondary as documented; isolated controlled runs."""
import argparse
import json
import os
import shutil
import subprocess
import time

import numpy as np

from run_discrete_energy_ledger import OUT
from run_low_energy_stopping_audit import ROOT, digest, write
from run_water230_depth_energy_order import DEFAULT_OUTPUT


def prepare():
    source=OUT/'fixed_source'
    if not source.exists():
        shutil.copytree(OUT/'source',source)
        path=source/'src/bfpm_solver.cu';text=path.read_text()
        old='F == d_F.data() && phys.no_spatial_clipping'
        assert text.count(old)==2
        text=text.replace(old,'phys.no_spatial_clipping');path.write_text(text)
        diff=subprocess.run(['diff','-u','--label','a/src/bfpm_solver.cu','--label','b/src/bfpm_solver.cu',
             str(OUT/'source/src/bfpm_solver.cu'),str(path)],capture_output=True,text=True)
        assert diff.returncode==1
        (OUT/'secondary_no_clipping_fix.patch').write_text(diff.stdout)
    build=OUT/'fixed_build'
    with (OUT/'fixed_build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    return build/'bfp_full_metric_solver'


def run(binary,nx):
    folder=OUT/f'fixed_nx{nx}'
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):return
    folder.mkdir(exist_ok=True)
    baseline=DEFAULT_OUTPUT/f'nx{nx}_ng500'
    manifest=json.loads((baseline/'run_manifest.json').read_text())
    for path,sha in manifest['inputs_sha256'].items():assert digest(path)==sha
    assert digest(manifest['stopping_table'])==manifest['stopping_table_sha256']
    command=manifest['command'].copy();command[0]=str(binary)
    command[command.index('--output-dir')+1]=str(folder)
    assert '--no-spatial-clipping' in command
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
    for key in ('BFPN_AUDIT_STOPPING_DELTA','BFPN_FULL_METRIC_SINE_ANGLE_FILE','BFPN_PCG_REFERENCE'):env.pop(key,None)
    write(folder/'run_manifest.json',{**manifest,'command':command,'binary_sha256':digest(binary),
        'fix_patch_sha256':digest(OUT/'secondary_no_clipping_fix.patch'),
        'change':'Apply existing no-spatial-clipping option to secondary as well as primary in full coupled transport; no dose formula changes'})
    started=time.time();write(folder/'status.json',{'complete':False,'started_unix':started})
    print(f'Start fixed Nx={nx}',flush=True)
    with (folder/'run.log').open('w') as log:
        p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',{'pid':p.pid});assert p.wait()==0
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    r=np.genfromtxt(baseline/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(d)==nx and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    primary_errors={k:float(max(abs(d[k]-r[k]))) for k in ('primary_material','primary_continuous','primary_stopping')}
    assert max(primary_errors.values())<1e-10
    cn=np.genfromtxt(folder/'cn_energy_ledger.csv',delimiter=',',names=True)
    assert len(cn)==4*nx and max(abs(cn['cn_residual']))<1e-9
    audits=[dict(x.split('=',1) for x in line.split() if '=' in x) for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for a in audits:
        assert int(a['over_1e-9'])==int(a['significant_breakdown'])==int(a['significant_maxiter'])==0
        assert float(a['max_true_rel'])<1e-9
    write(folder/'status.json',{'complete':True,'seconds':time.time()-started,'primary_errors':primary_errors,
        'max_cn_residual':float(max(abs(cn['cn_residual']))),'pcg_audits':audits})
    print(f'Finish fixed Nx={nx}: {time.time()-started:.1f}s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-only',action='store_true');args=p.parse_args()
    binary=prepare()
    if not args.build_only:
        for nx in (1000,2000):run(binary,nx)
