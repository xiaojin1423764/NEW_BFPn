"""Read-only FLUKA history attribution, fixed transport inputs and physics."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT,write,digest

OUT=ROOT/'primary_history_attribution'
BASE=ROOT/'consistent_source_primary_audit/fluka_primary_tagged'
FLUKA=Path('/home/xiaojin/Downloads/fluka4-5.2')
PLANES=[6.,20.,28.,30.,31.,32.,32.4,32.56,32.7,32.9,33.2,34.]


def scorer():
    text=(BASE/'tagged.f').read_text()
    text=text.replace("      INCLUDE 'genstk.inc'","      INCLUDE 'genstk.inc'\n      INCLUDE 'paprop.inc'")
    anchor='      LOGICAL OPENED'
    declarations='''      DOUBLE PRECISION CD(13,2),PD(13,2),SL(13,2),DE
      DOUBLE PRECISION LASTZ,LASTE,MAXZ,TOTALPATH,FIRST100Z
      INTEGER FATE,FATEN100,LASTM,IG,JT,IS,JD
      SAVE CD,PD,SL,LASTZ,LASTE,MAXZ,TOTALPATH,FIRST100Z
      SAVE FATE,FATEN100,LASTM
      LOGICAL HISTOPEN,DOSEOPEN
      SAVE HISTOPEN,DOSEOPEN
      DATA HISTOPEN/.FALSE./,DOSEOPEN/.FALSE./
'''
    assert text.count(anchor)==1;text=text.replace(anchor,declarations+anchor)
    anchor='      RETURN\n      ENTRY BXDRAW'
    tracking='''      IF(JTRACK.EQ.1.AND.LTRACK.EQ.1.AND.
     &   MREG.GE.2.AND.MREG.LE.14) THEN
         IG=MREG-1
         JT=1
         IF(N100.GT.0) JT=2
         DE=0D0
         DO JD=1,MTRACK
            DE=DE+DTRACK(JD)*1000D0
         END DO
         CD(IG,JT)=CD(IG,JT)+DE*WTRACK
         SL(IG,JT)=SL(IG,JT)+CTRACK*WTRACK
         TOTALPATH=TOTALPATH+CTRACK
         MAXZ=MAX(MAXZ,ZTRACK(NTRACK))
         LASTZ=ZTRACK(NTRACK)
         LASTE=MAX(ETRACK-AM(1),0D0)*1000D0
         LASTM=MREG
      END IF
      RETURN
      ENTRY BXDRAW'''
    assert text.count(anchor)==1;text=text.replace(anchor,tracking)
    text=text.replace('ETRACK-0.9382720813D0','ETRACK-AM(1)')
    anchor="      IF (.NOT. OPENED) THEN"
    escape='''      IF(JTRACK.EQ.1.AND.LTRACK.EQ.1.AND.
     &   ICODE.EQ.19.AND.NEWREG.EQ.1) THEN
         FATE=900
         FATEN100=N100
         LASTZ=ZSCO
         LASTE=MAX(ETRACK-AM(1),0D0)*1000D0
         MAXZ=MAX(MAXZ,ZSCO)
         LASTM=MREG
      END IF
'''
    assert text.count(anchor)==1;text=text.replace(anchor,escape+anchor)
    old='''      ENTRY EEDRAW ( ICODE )
      IF (OPENED) FLUSH(67)
      RETURN
      ENTRY ENDRAW ( ICODE, MREG, RULL, XSCO, YSCO, ZSCO )
      RETURN
      ENTRY SODRAW
      RETURN'''
    new='''      ENTRY EEDRAW ( ICODE )
      IF(.NOT.HISTOPEN) THEN
         OPEN(UNIT=70,FILE='HISTORY.csv',STATUS='NEW')
         WRITE(70,'(A)') 'history,elastic100,inelastic101,delta103,' //
     &      'fate,fate_elastic100,last_region,z_cm,energy_MeV,' //
     &      'max_z_cm,path_cm,first_elastic_z_cm'
         OPEN(UNIT=71,FILE='TAGGED_DEPOSIT.csv',STATUS='NEW')
         WRITE(71,'(A)') 'history,slab,prior_elastic,' //
     &      'continuous_MeV,local_MeV,path_cm'
         HISTOPEN=.TRUE.
      END IF
      WRITE(70,701) NCASE,N100,N101,N103,FATE,FATEN100,LASTM,
     &             LASTZ,LASTE,MAXZ,TOTALPATH,FIRST100Z
 701  FORMAT(I10,6(',',I8),5(',',ES22.14))
      DO IG=1,13
         DO JT=1,2
            IF(CD(IG,JT).NE.0D0.OR.PD(IG,JT).NE.0D0.OR.
     &         SL(IG,JT).NE.0D0) THEN
               WRITE(71,702) NCASE,IG,JT-1,CD(IG,JT),PD(IG,JT),
     &                       SL(IG,JT)
 702           FORMAT(I10,2(',',I5),3(',',ES22.14))
            END IF
         END DO
      END DO
      RETURN
      ENTRY ENDRAW ( ICODE, MREG, RULL, XSCO, YSCO, ZSCO )
      IF(JTRACK.NE.1.OR.LTRACK.NE.1) RETURN
      IF(MREG.GE.2.AND.MREG.LE.14) THEN
         JT=1
         IF(N100.GT.0) JT=2
         PD(MREG-1,JT)=PD(MREG-1,JT)+RULL*1000D0*WTRACK
      END IF
      IF(ICODE.EQ.12.OR.ICODE.EQ.14.OR.ICODE.EQ.15) THEN
         FATE=ICODE
         FATEN100=N100
         LASTZ=ZSCO
         LASTE=MAX(ETRACK-AM(1),0D0)*1000D0
         MAXZ=MAX(MAXZ,ZSCO)
         LASTM=MREG
      END IF
      RETURN
      ENTRY SODRAW
      LASTCASE=NCASE
      N100=0
      N101=0
      N103=0
      FATE=0
      FATEN100=0
      LASTM=0
      LASTZ=0D0
      LASTE=-1D0
      MAXZ=0D0
      TOTALPATH=0D0
      FIRST100Z=-1D0
      DO IG=1,13
         DO JT=1,2
            CD(IG,JT)=0D0
            PD(IG,JT)=0D0
            SL(IG,JT)=0D0
         END DO
      END DO
      RETURN'''
    assert text.count(old)==1;text=text.replace(old,new)
    # Keep only nuclear event records; delta-ray event counts remain in tags.
    text=text.replace('      IF (ICODE.EQ.100) N100=N100+1',
        '''      IF(ICODE.EQ.100.AND.N100.EQ.0) FIRST100Z=ZSCO
      IF(ICODE.EQ.101) THEN
         FATE=101
         FATEN100=N100
         LASTZ=ZSCO
         LASTE=MAX(ETRACK-AM(1),0D0)*1000D0
         LASTM=MREG
      END IF
      IF (ICODE.EQ.100) N100=N100+1''')
    text=text.replace('ICODE.EQ.100.OR.ICODE.EQ.101.OR.ICODE.EQ.103','ICODE.EQ.100.OR.ICODE.EQ.101')
    return text


def load_csv(path):
    with path.open() as f:
        names=f.readline().strip().split(',')
    return np.loadtxt(path,delimiter=',',skiprows=1,dtype=[(n,'f8') for n in names])


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--histories',type=int,default=200000)
    p.add_argument('--seeds',type=int,nargs='+',default=[1231307,2231307])
    p.add_argument('--half-width',type=float,default=4.,help='Controlled lateral geometry audit; physics and beam unchanged')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    source=OUT/'attribution.f';text=scorer()
    if source.exists():
        assert source.read_text()==text,'Changed scorer requires a new audit directory'
    source.write_text(text)
    env=dict(os.environ,FLUPRO=str(FLUKA));binary=OUT/'fluka_attribution'
    for stage,cmd in [('compile',[str(FLUKA/'bin/fff'),source.name]),
                      ('link',[str(FLUKA/'bin/lfluka'),'-o',str(binary),'attribution.o'])]:
        with (OUT/f'{stage}.log').open('w') as log:
            subprocess.run(cmd,cwd=OUT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for seed in args.seeds:
        suffix='' if args.half_width==4 else f'_wide{args.half_width:g}'
        folder=OUT/f'n{args.histories}_s{seed}{suffix}';folder.mkdir(exist_ok=True)
        inp=(BASE/'tagged.inp').read_text().replace('1230111',str(seed)).replace('START       200000.0',f'START     {args.histories:10.1f}')
        if args.half_width!=4:
            assert 4<args.half_width<100
            inp=inp.replace('-4 4',f'{-args.half_width:g} {args.half_width:g}')
        if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
            assert (folder/'attribution.inp').read_text()==inp
            assert json.loads((folder/'status.json').read_text())['scorer_sha256']==digest(source)
            continue
        assert not (folder/'attribution001_HISTORY.csv').exists(),'Incomplete run needs new output directory'
        (folder/'attribution.inp').write_text(inp)
        cmd=[str(FLUKA/'bin/rfluka'),'-e',str(binary),'-M','1','attribution']
        write(folder/'manifest.json',dict(histories=args.histories,seed=seed,planes_cm=PLANES,
            lateral_half_width_cm=args.half_width,
            scorer_sha256=digest(source),input_sha256=digest(folder/'attribution.inp'),
            binary_sha256=digest(binary),command=cmd,fluka_version='4-5.2',
            scope='No transport/physics modifications; primary event tags, first crossing, fate and tagged primary deposition.'))
        write(folder/'status.json',{'complete':False});start=time.monotonic();print('Start',folder.name,flush=True)
        with (folder/'run.log').open('w') as log:
            subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        h=load_csv(folder/'attribution001_HISTORY.csv')
        c=load_csv(folder/'attribution001_PRIMARY_CROSSINGS.csv')
        assert len(h)==args.histories and len(np.unique(h['history']))==args.histories
        assert (c['generation']==1).all() and (c['particle']==1).all()
        assert (c['prior_inelastic101']==0).all()
        assert np.isfinite(h.view(float)).all() and np.isfinite(c.view(float)).all()
        write(folder/'status.json',dict(complete=True,seconds=time.monotonic()-start,
            scorer_sha256=digest(source),histories=args.histories,
            csv_sha256={f.name:digest(f) for f in folder.glob('attribution001_*.csv')}))
        print('Finish',folder.name,flush=True)


if __name__=='__main__':
    main()
