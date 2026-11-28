"""Check opt-in behavior, endpoint storage and modal closure before full runs."""
import json
import os
from pathlib import Path
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parent
env=os.environ.copy()
env['LD_LIBRARY_PATH']=':'.join(str(p) for p in (ROOT/'venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))
base=ROOT/'paper2000_xy14_angle11/water230'
manifest=json.loads((base/'run_manifest.json').read_text())
results={}
for variant,flags in [('default',[]),('weak',['--projected-source-weak-form'])]:
    out=ROOT/'controlled_audit'/f'weak_smoke_{variant}'
    out.mkdir(parents=True,exist_ok=True)
    cmd=manifest['command'].copy();cmd[0]=str(ROOT/'build-weak/bfp_full_metric_solver')
    cmd[cmd.index('--time')+1]='0.04';cmd[cmd.index('--output-dir')+1]=str(out)
    cmd+=flags
    with (out/'run.log').open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    p=np.loadtxt(out/'idd_output.txt');t=np.loadtxt(out/'idd_total_output.txt')
    b=np.loadtxt(base/'idd_output.txt')[:2]
    assert p.shape==(2,2) and np.allclose(p,b,rtol=0,atol=1e-12)
    if variant=='default':
        expected=np.loadtxt(base/'idd_total_output.txt')[:2]
        delta=float(np.max(abs(t-expected)));assert delta<1e-12
        results['default_vs_frozen_total_max_abs']=delta
    else:
        a=np.genfromtxt(out/'weak_source_energy_audit.csv',delimiter=',',names=True)
        active=a['mu_MeV']>0
        mass=float(max(abs(a['mean_mass'][active]-a['sigma'][active])))
        slope=float(max(abs(a['slope_mass'])))
        assert mass<1e-12 and slope<1e-12
        results.update(weak_mean_mass_max_residual=mass,weak_slope_mass_max_residual=slope)
(ROOT/'controlled_audit/weak_smoke_validation.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results),flush=True)
