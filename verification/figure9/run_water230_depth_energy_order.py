"""Water230 PCG11 depth 1000/2000/4000 and energy 500/1000/2000 runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, BASELINE, SOURCE, digest, write

DEFAULT_OUTPUT=ROOT/'water230_depth_energy_order_angle11'
BINARY=ROOT/'build-water230-pcg-optimized/bfp_full_metric_solver'


def run(output,nx,ng):
    folder=output/f'nx{nx}_ng{ng}'
    if folder.exists():
        status=json.loads((folder/'status.json').read_text())
        assert status['complete'] and digest(folder/'energy_moments.txt')==status['moments_sha256']
        return
    folder.mkdir()
    base=json.loads((BASELINE/'run_manifest.json').read_text())
    assert digest(BINARY)==base['binary_sha256']
    for path,sha in base['inputs_sha256'].items():assert digest(path)==sha,path
    assert digest(base['stopping_table'])==base['stopping_table_sha256']
    command=base['command'].copy();command[0]=str(BINARY);command[1]=str(nx)
    for flag,value in (('--ng',ng),('--time',40),('--lx',40),('--output-dir',folder)):
        command[command.index(flag)+1]=str(value)
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
    for key in ('BFPN_AUDIT_STOPPING_DELTA','BFPN_FULL_METRIC_SINE_ANGLE_FILE','BFPN_PCG_REFERENCE'):
        env.pop(key,None)
    started=time.time()
    write(folder/'run_manifest.json',{**base,'command':command,'grid':{**base['grid'],'nx':nx,'ng':ng},
        'dt_cm':40/nx,'energy_step_MeV':259/ng,'started_unix':started,
        'runner_sha256':digest(__file__),
        'input_note':'Original solver resamples the same input cross-section/source tables when Ng changes; no refit. This discretization is included in observed energy order.'})
    write(folder/'status.json',{'complete':False,'started_unix':started})
    print(f'Start nx={nx}, ng={ng}',flush=True)
    with (folder/'run.log').open('w') as log:
        process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',{'pid':process.pid,'started_unix':started})
        result=process.wait()
    assert result==0,f'Run failed: {folder}/run.log'
    values=np.loadtxt(folder/'energy_moments.txt').reshape(nx,ng,5)
    assert np.isfinite(values).all()
    np.testing.assert_array_equal(values[:,:,0],np.broadcast_to(np.arange(1,nx+1)[:,None],(nx,ng)))
    np.testing.assert_array_equal(values[:,:,2],np.broadcast_to(np.arange(ng),(nx,ng)))
    np.testing.assert_allclose(values[:,:,1],np.broadcast_to(np.arange(1,nx+1)[:,None]*(40/nx),(nx,ng)),rtol=0,atol=1e-11)
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(d)==nx and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    np.testing.assert_allclose(d['primary_material']+d['secondary_material'],np.loadtxt(folder/'idd_total_output.txt')[:,1],rtol=0,atol=1e-10)
    faces=np.loadtxt(folder/'stopping_faces_audit.csv',delimiter=',',skiprows=1)
    table=np.loadtxt(base['stopping_table'],delimiter=',',skiprows=1)
    assert faces.shape==(ng+1,3)
    np.testing.assert_allclose(faces[:,1],np.interp(faces[:,0],table[:,0],table[:,1]),rtol=1e-12)
    np.testing.assert_array_equal(faces[:,1],faces[:,2])
    log=(folder/'run.log').read_text()
    audits=[dict(x.split('=',1) for x in line.split() if '=' in x) for line in log.splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for a in audits:
        assert int(a['over_1e-9'])==0 and int(a['significant_breakdown'])==0 and int(a['significant_maxiter'])==0
        assert float(a['max_true_rel'])<1e-9
    write(folder/'status.json',{'complete':True,'seconds':time.time()-started,
        'moments_rows':nx*ng,'moments_sha256':digest(folder/'energy_moments.txt'),'pcg_audits':audits})
    print(f'Finished nx={nx}, ng={ng}: {time.time()-started:.1f}s',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();out=args.output.resolve();out.mkdir(exist_ok=args.resume)
    started=time.time()
    try:
        # Reuse the exact existing complete run and preserve its manifest/hash.
        target=out/'nx2000_ng500'
        if not target.exists():target.symlink_to(BASELINE,target_is_directory=True)
        for nx,ng in ((1000,500),(2000,500),(4000,500),(500,500),(500,1000),(500,2000)):
            write(out/'status.json',{'complete':False,'current':{'nx':nx,'ng':ng},'started_unix':started})
            run(out,nx,ng)
        subprocess.run([str(ROOT/'venv/bin/python'),str(ROOT/'analyze_water230_depth_energy_order.py'),'--output',str(out)],check=True)
        write(out/'status.json',{'complete':True,'phase':'complete','seconds':time.time()-started})
    except BaseException as exc:
        write(out/'status.json',{'complete':False,'error':repr(exc),'seconds':time.time()-started});raise


if __name__=='__main__':main()
