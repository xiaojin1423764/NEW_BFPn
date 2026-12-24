#!/usr/bin/env python3
"""Save USDRAW products, STUPRF stack identity, and primary trajectory restarts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
FLUKA = Path('/home/xiaojin/Downloads/fluka4-5.2')
TEMPLATE = HERE / 'consistent_source_primary_audit/fluka_removal_usdraw/removal.f'
INPUT = HERE / 'primary_elastic_jump_audit/fluka_continuation/continuation.inp'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scorer(histories, crosscheck=False):
    base = TEMPLATE.read_text().replace("      INCLUDE 'trackr.inc'", """      INCLUDE 'trackr.inc'
      INCLUDE 'genstk.inc'
      INTEGER EV, PENDING, OLDCASE, IP
      DOUBLE PRECISION MU, ZEV, RESTART
      SAVE EV, PENDING, OLDCASE, ZEV
      DATA EV/0/, PENDING/0/, OLDCASE/-1/, ZEV/0D0/""", 1)
    base = base.replace('NHIST=200000', f'NHIST={histories}', 1)
    base = base.replace('         OPENED = .TRUE.', """         OPEN(UNIT=68,FILE='NUCLEAR_EVENTS.csv',STATUS='NEW')
         WRITE(68,'(A)') 'history,event,code,n_gen,x,y,z,ein,w'
         OPEN(UNIT=69,FILE='GEN_PROTONS.csv',STATUS='NEW')
         WRITE(69,'(A)') 'event,index,eout,mu,w,dx,dy,dz'
         OPEN(UNIT=70,FILE='RESTART.csv',STATUS='NEW')
         WRITE(70,'(A)') 'history,event,x,y,z,ein,dx,dy,dz'
         OPENED = .TRUE.""", 1)
    hook = '      PATHLEN = 0.0D0'
    base = base.replace(hook, """      IF (NCASE.EQ.OLDCASE.AND.PENDING.NE.0) THEN
         RESTART=PEKIN
         DO J=1,MTRACK
            RESTART=RESTART+MAX(DTRACK(J),0D0)*1000D0
         END DO
         WRITE(70,501) NCASE,PENDING,XTRACK(0),YTRACK(0),
     &      ZTRACK(0),RESTART,CXTRCK,CYTRCK,CZTRCK
 501     FORMAT(I10,',',I10,7(',',ES21.13))
         PENDING=0
      END IF
""" + hook, 1)
    hook = '      IF (ICODE .EQ. 101) THEN'
    base = base.replace(hook, """      IF (ICODE.EQ.100.OR.ICODE.EQ.101) THEN
         EV=EV+1
         PENDING=EV
         OLDCASE=NCASE
         ZEV=ZSCO
         WRITE(68,502) NCASE,EV,ICODE,NP,XSCO,YSCO,ZSCO,
     &        PEKIN,WTRACK
 502     FORMAT(I10,3(',',I10),5(',',ES21.13))
         DO IP=1,NP
            IF (KPART(IP).NE.1) CYCLE
            MU=CXTRCK*CXR(IP)+CYTRCK*CYR(IP)+CZTRCK*CZR(IP)
            WRITE(69,503) EV,IP,TKI(IP)*1000D0,MU,WEI(IP),
     &                    CXR(IP),CYR(IP),CZR(IP)
 503        FORMAT(I10,',',I10,6(',',ES21.13))
         END DO
      END IF
""" + hook, 1)
    stack = (FLUKA/'src/user/stuprf.f').read_text()
    stack = stack.replace("      INCLUDE 'trackr.inc'", """      INCLUDE 'trackr.inc'
      INCLUDE 'caslim.inc'
      INCLUDE 'genstk.inc'
      LOGICAL RECOPEN
      SAVE RECOPEN
      DATA RECOPEN/.FALSE./""", 1)
    stack = stack.replace('      RETURN', """      IF (IJ.EQ.1.AND.LTRACK.EQ.1.AND.MREG.EQ.2.AND.
     &    ILOFLK(NPFLKA).EQ.1) THEN
         IF (.NOT.RECOPEN) THEN
            OPEN(UNIT=71,FILE='STACK_PROTONS.csv',STATUS='NEW')
            WRITE(71,'(A)') 'history,index,npprmr,gen,trackid,' //
     &          'x,y,z,eout,w,dx,dy,dz'
            RECOPEN=.TRUE.
         END IF
         WRITE(71,504) NCASE,NPSECN,NPPRMR,LOFLK(NPFLKA),
     &      ISPARK(MKBMX2,NPFLKA),XX,YY,ZZ,TKEFLK(NPFLKA)*1000D0,
     &      WTFLK(NPFLKA),TXFLK(NPFLKA),TYFLK(NPFLKA),TZFLK(NPFLKA)
 504     FORMAT(I10,4(',',I10),8(',',ES21.13))
      END IF
      RETURN""", 1)
    if crosscheck:
        base = base.replace('         OPENED = .TRUE.', """         OPEN(UNIT=72,FILE='PROMPT_RECOIL.csv',STATUS='NEW')
         WRITE(72,'(A)') 'history,code,x,y,z,rull_MeV,w'
         OPEN(UNIT=73,FILE='TRANSPORT_START.csv',STATUS='NEW')
         WRITE(73,'(A)') 'history,trackid,ltrack,x,y,z'
         OPENED = .TRUE.""", 1)
        base = base.replace('      IF (JTRACK .NE. 1 .OR. LTRACK .NE. 1 .OR. MREG .NE. 2)', """      IF (MREG.EQ.2.AND.JTRACK.EQ.1.AND.
     &    ISPUSR(MKBMX2-1).EQ.1) THEN
         WRITE(73,505) NCASE,ISPUSR(MKBMX2),LTRACK,XTRACK(0),
     &                 YTRACK(0),ZTRACK(0)
 505     FORMAT(I10,2(',',I10),3(',',ES21.13))
         ISPUSR(MKBMX2-1)=0
      END IF
      IF (JTRACK .NE. 1 .OR. LTRACK .NE. 1 .OR. MREG .NE. 2)""", 1)
        base = base.replace('      ENTRY ENDRAW ( ICODE, MREG, RULL, XSCO, YSCO, ZSCO )', """      ENTRY ENDRAW ( ICODE, MREG, RULL, XSCO, YSCO, ZSCO )
      IF (OPENED.AND.MREG.EQ.2.AND.LTRACK.EQ.1.AND.
     &    (ICODE.EQ.10.OR.ICODE.EQ.11).AND.
     &    (JTRACK.EQ.1.OR.J0TRK.EQ.1)) THEN
         WRITE(72,506) NCASE,ICODE,XSCO,YSCO,ZSCO,RULL*1000D0,
     &                 WTRACK
 506     FORMAT(I10,',',I10,5(',',ES21.13))
      END IF""", 1)
        stack = stack.replace('         IF (.NOT.RECOPEN) THEN', '''         IF (NPPRMR.EQ.0) ISPARK(MKBMX2-1,NPFLKA)=1
         IF (.NOT.RECOPEN) THEN''', 1)
    return base + '\n' + stack


def run(out, seed, histories, crosscheck=False):
    out.mkdir(parents=True)
    card = INPUT.read_text().replace('1230227', str(seed)).replace('200000.0', f'{histories}.0')
    (out/'lineage.inp').write_text(card)
    (out/'lineage.f').write_text(scorer(histories,crosscheck))
    env = os.environ.copy()
    env['FLUPRO'] = str(FLUKA)
    for stage, command in (
        ('compile', ['fff', 'lineage.f']),
        ('link', ['lfluka', '-o', 'lineage_solver', 'lineage.o']),
        ('run', ['rfluka', '-e', str(out/'lineage_solver'), '-M', '1', 'lineage']),
    ):
        with (out/f'{stage}.log').open('w') as log:
            subprocess.run([str(FLUKA/'bin'/command[0]), *command[1:]], cwd=out,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    files = [out/n for n in ('lineage.inp', 'lineage.f', 'lineage_solver')]
    files += sorted(out.glob('lineage001_*.csv'))
    if len(files) != (10 if crosscheck else 8) or any(p.stat().st_size == 0 for p in files):
        raise RuntimeError(f'Missing scorer products: {files}')
    (out/'manifest.json').write_text(json.dumps(dict(seed=seed, histories=histories,
        fluka_version=(FLUKA/'Version.tag').read_text().strip(), files={p.name:digest(p) for p in files}),indent=2)+'\n')
    print(out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--histories', type=int, required=True)
    p.add_argument('--crosscheck',action='store_true')
    a = p.parse_args()
    with ThreadPoolExecutor(max_workers=min(len(a.seeds), 3)) as pool:
        list(pool.map(lambda seed: run(a.out.resolve()/str(seed), seed, a.histories, a.crosscheck), a.seeds))


if __name__ == '__main__':
    main()
