#!/usr/bin/env python3
"""Measure PBONE ICODE 101 collision-local deposition per proton path, independently of the sphere."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

from audit_bone230_core_implementation import HERE, digest
from fluka_reference import FLUKA, MATERIALS, write
from run_bone230_secondary_reaction_moments import OUT

SEEDS=(4240703,5240703)
SOURCE=HERE/'bone_secondary_reaction_calibration.f.in'


def deck(seed,histories):
    _, _, materials=MATERIALS['bone']
    return '\n'.join(['TITLE','PBONE material calibration: proton reaction local and outgoing energy',
        'FREE','DEFAULTS,0,0,0,0,0,0,HADROTHE','BEAM,-0.25,0,0,0,0,1,PROTON','BEAMPOS,0,0,1',
        'GEOBEGIN,0,0,0,0,0,0,COMBNAME','  0 0','RPP world -100 100 -100 100 -100 100',
        'RPP target -30 30 -30 30 0 50','END','regBH 5 +world -target','regTarg 5 +target','END','GEOEND',
        *materials,'ASSIGNMAT,PBONE,regTarg','ASSIGNMAT,BLCKHOLE,regBH',
        f'RANDOMIZ,1,{seed}','USERDUMP,100,49,0,1,0,0,PBONEREA',f'START,{histories}','STOP',''])


def calibration(out,histories,seed):
    folder=out/str(seed)
    folder.mkdir(exist_ok=False)
    (folder/'cal.f').write_text(SOURCE.read_text().replace('@HISTORIES@',str(histories)))
    (folder/'cal.inp').write_text(deck(seed,histories))
    env=dict(os.environ,FLUPRO=str(FLUKA))
    cmds=(('fff','cal.f'),('lfluka','-o','cal_fluka','cal.o'),('rfluka','-e','./cal_fluka','-M','1','cal'))
    state=dict(seed=seed,histories=histories,incident_MeV=250.,deck_sha256=digest(folder/'cal.inp'),
               hook_sha256=digest(folder/'cal.f'))
    try:
        write(folder/'status.json',dict(state,state='running'))
        for cmd in cmds:
            with (folder/f'{cmd[0]}.log').open('w') as log:
                subprocess.run([str(FLUKA/'bin'/cmd[0]),*cmd[1:]],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        if 'Total CPU time used to follow all primary particles' not in (folder/'cal001.out').read_text():
            raise RuntimeError('FLUKA transport did not finish')
        hashes={n:digest(folder/n) for n in ('cal001_REACTIONS.csv','cal001_LOCAL.csv','cal001_PATH.csv')}
        write(folder/'status.json',dict(state,state='complete',sha256=hashes))
    except Exception as exc:
        write(folder/'status.json',dict(state,state='failed',error=repr(exc)))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT/'calibration')
    p.add_argument('--histories',type=int,default=200000)
    args=p.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        futures=[pool.submit(calibration,out,args.histories,seed) for seed in SEEDS]
        for job in futures: job.result()


if __name__=='__main__':
    main()
