#!/usr/bin/env python3
"""Replay mirror-symmetric sphere runs with matched 101-birth energy debit in dose."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
from rerun_primary_loss_once import DEFAULT_WORK, build, digest, verify_mirror, write
from run_sigma101_mirror import CASES, SIDES
from run_mirror_pair import GRID
from run_sphere import HERE

OUTPUT = HERE/'results/sigma101-mirror-dual-20261223-source-aware'
SCORER_FLAG = 'BFPN_SPHERE_PRIMARY_LOSS_ONCE'
SOURCE_FLAG = 'BFPN_SPHERE_SOURCE_AWARE_LOSS'

def replay(original, folder, binary):
    prev=json.loads((original/'run_manifest.json').read_text())
    if prev['status']!='complete' or digest(Path(prev['command'][0]))!=prev['binary_sha256']:
        raise ValueError(f'Unverified original run: {original}')
    for name, checksum in prev['inputs_sha256'].items():
        if digest(Path(name))!=checksum: raise ValueError(f'Input changed: {name}')
    command=[str(binary),*prev['command'][1:]]
    command[command.index('--output-dir')+1]=str(folder)
    environment={**prev['environment'],SCORER_FLAG:'1',SOURCE_FLAG:'1'}
    manifest=dict(prev,command=command,environment=environment,status='running',binary_sha256=digest(binary),original_run=str(original),
      dose_formula={'primary':'P0 + Lp - Q101, for audit','total':'P0 + Lp - Q101 + S0 + Ls'})
    manifest.pop('verification',None)
    folder.mkdir(parents=True,exist_ok=True); write(folder/'run_manifest.json',manifest)
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    with (folder/'run.log').open('w') as log:
        result=subprocess.run(command,env={**env,**environment},stdout=log,stderr=subprocess.STDOUT)
    manifest['returncode']=result.returncode
    manifest['status']='complete' if result.returncode==0 and (folder/'sphere_dose_source_aware_planes.csv').is_file() else 'failed'
    write(folder/'run_manifest.json',manifest); result.check_returncode()

def main():
    out=OUTPUT.resolve(); old=DEFAULT_WORK.resolve(); out.mkdir(parents=True,exist_ok=True)
    write(out/'queue_status.json',dict(state='building',completed=[]))
    write(out/'mirror_validation.json',verify_mirror(old))
    binary=build(old,out)
    done=[]
    try:
        for material in ('water100','bone230'):
            for incidence in CASES:
                for side in SIDES[:1]:
                    rel=Path(material)/'gpu'/incidence/side/incidence
                    print(f'Source-aware dose replay: {rel}',flush=True)
                    write(out/'queue_status.json',dict(state='gpu',current=str(rel),completed=done))
                    replay(old/rel,out/rel,binary);done.append(str(rel))
        write(out/'queue_status.json',dict(state='complete',completed=done,grid=GRID,mirror=True))
    except Exception as exc:
        write(out/'queue_status.json',dict(state='failed',error=repr(exc),completed=done));raise
if __name__=='__main__': main()
