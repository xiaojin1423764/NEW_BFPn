"""Single-variable water230 comparisons, retaining the user's latest grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('variant', choices=['weighted', 'projected', 'weighted_projected', 'eq61', 'weighted_eq61', 'energy500_notransport', 'energy1000_notransport', 'reference_secondary','weak_shared','weak_reference_secondary'])
a = p.parse_args()
base = json.loads((ROOT/'paper2000_xy14_angle11/water230/run_manifest.json').read_text())
out = ROOT/'controlled_audit'/a.variant/'water230'
out.mkdir(parents=True, exist_ok=True)
cmd = base['command'].copy()
cmd[cmd.index('--output-dir')+1] = str(out)
if a.variant.startswith('weighted'):
    cmd.remove('--paper-strict')
    cmd += ['--secondary-source-q1-only', '--t-weighted-sipg-penalty']
if 'projected' in a.variant:
    cmd += ['--initial-energy-dg-projection']
if 'eq61' in a.variant:
    cmd[0]=str(ROOT/'build-eq61/bfp_full_metric_solver')
if a.variant.endswith('_notransport'):
    ng=1000 if a.variant.startswith('energy1000') else 500
    for flag in ['--ny','--nz']: cmd[cmd.index(flag)+1]='2'
    cmd[cmd.index('--ng')+1]=str(ng)
    cmd+=['--no-transport']
    base['user_grids']=dict(base['user_grids'],ny=2,nz=2,ng=ng)
if a.variant.endswith('reference_secondary'):
    secondary=ROOT.parents[2]/'BFPn_GPU/results/fluka_sigma_refit/water_230_a4_protons_eventid_fit_20260903/secondary_source'
    cmd+=['--secondary-data',str(secondary)]
    base['inputs_sha256']=dict(base['inputs_sha256'],**{
        str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in secondary.glob('*.txt')})
if a.variant.startswith('weak_'):
    cmd[0]=str(ROOT/'build-weak/bfp_full_metric_solver')
    cmd+=['--projected-source-weak-form']
manifest = dict(base, command=cmd, variant=a.variant,
    note='Controlled diagnostic: same binary, material tables, geometry, source projection, scoring and user grid as baseline; no fitted tables.')
if 'eq61' in a.variant or a.variant.startswith('weak_'):
    source=ROOT/('weak-source' if a.variant.startswith('weak_') else 'eq61-source')
    manifest['source_sha256']={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ['src','include'] for p in (source/folder).glob('*') if p.is_file()}
    manifest['binary_sha256']=hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest()
    manifest['note']='Eq61 source projection corrected; all other operators, inputs, geometry and user grid retained.'
if a.variant.endswith('_notransport'):
    manifest['note']='Homogeneous diagnostic only: no transverse transport, with separable transverse factor canceled by normalization. Isolates Ng sensitivity while retaining angular/energy/source operators; not a replacement for the user-grid production run.'
if a.variant.endswith('reference_secondary'):
    manifest['note']='Only secondary source table changed to the already-published BFPn_GPU Figure9 input. Primary/loss table, S=T=1, source kernel formula, score and user grid retained. No new parameter fitting and no primary straggling fit table.'
if a.variant.startswith('weak_'):
    manifest['note']='Opt-in weak energy source projection: destination-bin integration, same-bin transfer, correct incoming slope projection. Dose Eq112+Eq113, primary inputs and state operators unchanged. Reference-secondary suffix selects the already-published source table; no new fitting.'
(out/'run_manifest.json').write_text(json.dumps(manifest, indent=2))
env = os.environ.copy()
env['LD_LIBRARY_PATH'] = ':'.join(str(x) for x in (ROOT/'venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))+':'+env.get('LD_LIBRARY_PATH','')
env['OMP_NUM_THREADS']='4'
t = time.monotonic()
(out/'status.json').write_text(json.dumps({'complete':False,'state':'running'}))
with (out/'run.log').open('w') as f:
    try:
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    except subprocess.CalledProcessError as exc:
        (out/'status.json').write_text(json.dumps({'complete':False,'state':'failed','returncode':exc.returncode}))
        raise
(out/'status.json').write_text(json.dumps({'complete':True,'seconds':time.monotonic()-t,
    'idd_sha256':hashlib.sha256((out/'idd_output.txt').read_bytes()).hexdigest()},indent=2))
print(a.variant, 'complete', time.monotonic()-t, flush=True)
