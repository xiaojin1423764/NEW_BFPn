"""Energy subsystem controls; no secondary, angle diffusion or transverse flow."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
ROOT=Path(__file__).resolve().parent
env=os.environ.copy()
env['LD_LIBRARY_PATH']=':'.join(str(p) for p in (ROOT/'venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))
base=json.loads((ROOT/'paper2000_xy14_angle11/water230/run_manifest.json').read_text())
for ng,projection in [(500,True),(1000,False),(2000,False)]:
    name=f'gpu_ng{ng}'+('_projected' if projection else '')
    out=ROOT/'independent_energy_reference'/name
    out.mkdir(exist_ok=True)
    c=base['command'].copy()
    for flag in ['--ny','--nz']:c[c.index(flag)+1]='2'
    c[c.index('--ng')+1]=str(ng);c[c.index('--output-dir')+1]=str(out)
    c+=['--energy-only','--no-transport','--no-angle','--primary-only']
    if projection:c+=['--initial-energy-dg-projection']
    m=dict(base,command=c,note='Independent energy operator diagnostic only; score Eq112 retained.')
    (out/'manifest.json').write_text(json.dumps(m,indent=2))
    t=time.monotonic()
    with (out/'run.log').open('w') as f:subprocess.run(c,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    (out/'status.json').write_text(json.dumps({'complete':True,'seconds':time.monotonic()-t,
        'idd_sha256':hashlib.sha256((out/'idd_output.txt').read_bytes()).hexdigest()},indent=2))
    print(name,'complete',time.monotonic()-t,flush=True)
