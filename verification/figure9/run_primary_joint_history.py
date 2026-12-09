"""Diagnostic same-primary elastic energy/direction transitions and range budget."""
import argparse
import json
import os
import subprocess
import time

import numpy as np

from run_primary_history_attribution import scorer,BASE,FLUKA,PLANES,load_csv
from run_low_energy_stopping_audit import ROOT,write,digest

OUT=ROOT/'primary_joint_history'


def joint_scorer():
    text=scorer()
    text=text.replace("      INCLUDE 'paprop.inc'","      INCLUDE 'paprop.inc'\n      INCLUDE 'flkstk.inc'")
    anchor='      LOGICAL OPENED'
    declarations='''      INTEGER NCAND,JE,IBEST,NMATCH,NFAIL,EVENTSEQ
      DOUBLE PRECISION CE(1000),CX(1000),CY(1000),CZ(1000)
      DOUBLE PRECISION ECIN,EVENTZ,EVENTPATH,ICX,ICY,ICZ
      DOUBLE PRECISION ESTIMATE,BEST,SECOND,DIFF,OBS,DELOSS,EINIT
      LOGICAL PENDING,JOINOPEN
      SAVE CE,CX,CY,CZ,ECIN,EVENTZ,EVENTPATH,ICX,ICY,ICZ
      SAVE NCAND,NMATCH,NFAIL,EVENTSEQ,PENDING,JOINOPEN,EINIT
      DATA PENDING/.FALSE./,JOINOPEN/.FALSE./
'''
    assert text.count(anchor)==1;text=text.replace(anchor,declarations+anchor)
    anchor='      IF(JTRACK.EQ.1.AND.LTRACK.EQ.1.AND.\n     &   MREG.GE.2.AND.MREG.LE.14) THEN'
    match='''      IF(PENDING.AND.JTRACK.EQ.1.AND.LTRACK.EQ.1) THEN
         ESTIMATE=MAX(ETRACK-AM(1),0D0)*1000D0
         DO JE=1,MTRACK
            ESTIMATE=ESTIMATE+DTRACK(JE)*1000D0
         END DO
         BEST=1D30
         SECOND=1D30
         IBEST=0
         DO JE=1,NCAND
            DIFF=ABS(CE(JE)-ESTIMATE)
            IF(DIFF.LT.BEST) THEN
               SECOND=BEST
               BEST=DIFF
               IBEST=JE
            ELSE
               SECOND=MIN(SECOND,DIFF)
            END IF
         END DO
         IF(IBEST.GT.0) THEN
            OBS=ICX*CX(IBEST)+ICY*CY(IBEST)+ICZ*CZ(IBEST)
            NMATCH=NMATCH+1
            WRITE(72,801) NCASE,EVENTSEQ,NCAND,ECIN,CE(IBEST),
     &         EVENTZ,EVENTPATH,OBS,ICZ,CZ(IBEST),BEST,SECOND,
     &         ESTIMATE
 801        FORMAT(I10,2(',',I8),10(',',ES22.14))
         ELSE
            NFAIL=NFAIL+1
         END IF
         PENDING=.FALSE.
      END IF
'''
    assert text.count(anchor)==1;text=text.replace(anchor,match+anchor)
    anchor='      ENTRY SODRAW\n'
    reset='''      NMATCH=0
      NFAIL=0
      EVENTSEQ=0
      PENDING=.FALSE.
      EINIT=TKEFLK(NPFLKA)*1000D0
      IF(.NOT.JOINOPEN) THEN
         OPEN(UNIT=72,FILE='JOINT_EVENTS.csv',STATUS='NEW')
         WRITE(72,'(A)') 'history,event,candidates,energy_in,' //
     &      'energy_out,z_cm,path_cm,cos_scatter,cos_in,cos_out,' //
     &      'match_residual,second_residual,reconstructed_entry'
         OPEN(UNIT=73,FILE='JOINT_COUNTS.csv',STATUS='NEW')
         WRITE(73,'(A)') 'history,energy_initial,elastic100,' //
     &      'matched,unresolved,pending'
         JOINOPEN=.TRUE.
      END IF
'''
    assert text.count(anchor)==1;text=text.replace(anchor,anchor+reset)
    anchor='      ENTRY EEDRAW ( ICODE )\n'
    final='''      WRITE(73,802) NCASE,EINIT,N100,NMATCH,NFAIL,
     &              MERGE(1,0,PENDING)
 802  FORMAT(I10,',',ES22.14,4(',',I8))
'''
    assert text.count(anchor)==1;text=text.replace(anchor,anchor+final)
    anchor='      IF(ICODE.EQ.100.AND.N100.EQ.0) FIRST100Z=ZSCO'
    save='''      IF(ICODE.EQ.100) THEN
         IF(PENDING) NFAIL=NFAIL+1
         EVENTSEQ=EVENTSEQ+1
         NCAND=0
         ECIN=MAX(ETRACK-AM(1),0D0)*1000D0
         EVENTZ=ZSCO
         EVENTPATH=TOTALPATH
         ICX=CXTRCK
         ICY=CYTRCK
         ICZ=CZTRCK
         DO JE=1,NP
            IF(KPART(JE).EQ.1.AND.NCAND.LT.1000) THEN
               NCAND=NCAND+1
               CE(NCAND)=MAX(TKI(JE),0D0)*1000D0
               CX(NCAND)=CXR(JE)
               CY(NCAND)=CYR(JE)
               CZ(NCAND)=CZR(JE)
            END IF
         END DO
         PENDING=.TRUE.
      END IF
'''
    assert text.count(anchor)==1;text=text.replace(anchor,save+anchor)
    return text


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--histories',type=int,default=200000)
    p.add_argument('--seeds',type=int,nargs='+',default=[1231407,2231407])
    args=p.parse_args();OUT.mkdir(exist_ok=True)
    source=OUT/'joint.f';text=joint_scorer()
    if source.exists():assert source.read_text()==text,'Changed scorer needs a new output directory'
    source.write_text(text)
    binary=OUT/'fluka_joint';env=dict(os.environ,FLUPRO=str(FLUKA))
    for stage,cmd in [('compile',[str(FLUKA/'bin/fff'),source.name]),
                      ('link',[str(FLUKA/'bin/lfluka'),'-o',str(binary),'joint.o'])]:
        with (OUT/f'{stage}.log').open('w') as log:
            subprocess.run(cmd,cwd=OUT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for seed in args.seeds:
        folder=OUT/f'n{args.histories}_s{seed}';folder.mkdir(exist_ok=True)
        inp=(BASE/'tagged.inp').read_text().replace('1230111',str(seed)).replace('START       200000.0',f'START     {args.histories:10.1f}')
        inp=inp.replace('-4 4','-40 40')
        if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
            assert (folder/'joint.inp').read_text()==inp
            assert json.loads((folder/'status.json').read_text())['scorer_sha256']==digest(source)
            continue
        assert not (folder/'joint001_JOINT_EVENTS.csv').exists()
        (folder/'joint.inp').write_text(inp)
        cmd=[str(FLUKA/'bin/rfluka'),'-e',str(binary),'-M','1','joint']
        write(folder/'manifest.json',dict(histories=args.histories,seed=seed,half_width=40,
            scorer_sha256=digest(source),input_sha256=digest(folder/'joint.inp'),binary_sha256=digest(binary),
            command=cmd,planes_cm=PLANES,scope='Read-only same-primary transition candidates matched to next primary entry, full history and actual path; no physics changes.'))
        print('Start',folder.name,flush=True);start=time.monotonic()
        with (folder/'run.log').open('w') as log:
            subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        h=load_csv(folder/'joint001_HISTORY.csv');count=load_csv(folder/'joint001_JOINT_COUNTS.csv')
        events=load_csv(folder/'joint001_JOINT_EVENTS.csv')
        assert len(h)==len(count)==args.histories
        np.testing.assert_array_equal(h['elastic100'],count['elastic100'])
        np.testing.assert_array_equal(count['matched']+count['unresolved']+count['pending'],count['elastic100'])
        assert int(count['matched'].sum())==len(events)
        assert np.isfinite(events.view(float)).all()
        write(folder/'status.json',dict(complete=True,seconds=time.monotonic()-start,
            scorer_sha256=digest(source),csv_sha256={f.name:digest(f) for f in folder.glob('joint001_*.csv')}))
        print('Finish',folder.name,flush=True)


if __name__=='__main__':main()
