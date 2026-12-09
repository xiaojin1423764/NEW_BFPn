"""Identify post-elastic beam-primary by its subsequent LTRACK=1 trajectory.

Do not label the highest-energy outgoing proton as the original projectile.
Match next primary track entrance energy against all outgoing proton energies.
"""
import os
from pathlib import Path
import subprocess

from run_low_energy_stopping_audit import ROOT,write,digest

OUT=ROOT/'primary_elastic_jump_audit'


def main():
    folder=OUT/'fluka_continuation';folder.mkdir(parents=True,exist_ok=True)
    external=Path('/home/xiaojin/projects/github/BFPn_GPU')
    base=(external/'fluka_inputs/a4_fit/mgdraw_primary_removal_track_split.f').read_text()
    base=base.replace("      INCLUDE 'trackr.inc'","      INCLUDE 'trackr.inc'\n      INCLUDE 'genstk.inc'")
    base=base.replace('NHIST=100000','NHIST=200000')
    base=base.replace('#ifdef PAPERGRID\n','').replace('#else\n      PARAMETER (EMIN=0.0D0, EMAX=259.0D0)\n#endif','')
    declaration='''      INTEGER LASTCASE,NCAND,IP,IBEST,EVENTSEQ
      DOUBLE PRECISION CENERGY(1000),CTHETA(1000),BEFORE,EVENTZ
      DOUBLE PRECISION ESTIMATED,RESIDUAL,BEST,SECOND,COSTH
      LOGICAL PENDING
      SAVE LASTCASE,NCAND,CENERGY,CTHETA,BEFORE,EVENTZ,PENDING
      SAVE EVENTSEQ
      DATA LASTCASE/-1/,NCAND/0/,PENDING/.FALSE./,EVENTSEQ/0/
'''
    base=base.replace('      INTEGER NBIN, NHIST',declaration+'      INTEGER NBIN, NHIST',1)
    anchor="         OPEN (UNIT=67, FILE='PRIMARY_REMOVAL.csv'"
    extra='''         OPEN(UNIT=68,FILE='ELASTIC_CONTINUATION.csv',STATUS='NEW')
         WRITE(68,'(A)') 'history,event,z_cm,incoming_MeV,' //
     &    'outgoing_MeV,theta_deg,matching_residual_MeV,' //
     &    'second_matching_residual_MeV,candidates'
         OPEN(UNIT=69,FILE='ELASTIC_CANDIDATES.csv',STATUS='NEW')
         WRITE(69,'(A)') 'history,event,z_cm,incoming_MeV,' //
     &    'outgoing_MeV,theta_deg'
'''
    assert base.count(anchor)==1;base=base.replace(anchor,extra+anchor)
    anchor='      IF (JTRACK .NE. 1 .OR. LTRACK .NE. 1 .OR. MREG .NE. 2)'
    reset='''      IF (NCASE.NE.LASTCASE) THEN
         LASTCASE=NCASE
         PENDING=.FALSE.
      END IF
'''
    # A primary trajectory's entrance = exit plus its continuous loss. Use it
    # only to identify the saved GENSTK energy; do not score the reconstruction
    # as a measured outgoing energy. Matching residuals are retained.
    match='''      IF (PENDING.AND.JTRACK.EQ.1.AND.LTRACK.EQ.1) THEN
         ESTIMATED=MAX(ETRACK-0.9382720813D0,0D0)*1000D0
         DO J=1,MTRACK
            ESTIMATED=ESTIMATED+MAX(DTRACK(J),0D0)*1000D0
         END DO
         BEST=1D30
         SECOND=1D30
         IBEST=0
         DO IP=1,NCAND
            RESIDUAL=ABS(CENERGY(IP)-ESTIMATED)
            IF (RESIDUAL.LT.BEST) THEN
               SECOND=BEST
               BEST=RESIDUAL
               IBEST=IP
            ELSE
               SECOND=MIN(SECOND,RESIDUAL)
            END IF
         END DO
         IF (IBEST.GT.0) THEN
            WRITE(68,501) NCASE,EVENTSEQ,EVENTZ,BEFORE,
     &       CENERGY(IBEST),CTHETA(IBEST),BEST,SECOND,NCAND
 501        FORMAT(I10,',',I10,6(',',ES20.12),',',I6)
         END IF
         PENDING=.FALSE.
      END IF
'''
    pos=base.index(anchor)
    base=base[:pos]+reset+match+base[pos:]
    anchor='      ENTRY USDRAW ( ICODE, MREG, XSCO, YSCO, ZSCO )\n'
    base=base.replace(anchor,anchor+reset)
    anchor='      IF (ICODE .EQ. 101) THEN'
    save='''      IF (ICODE.EQ.100) THEN
         EVENTSEQ=EVENTSEQ+1
         NCAND=0
         BEFORE=PEKIN
         EVENTZ=ZSCO
         DO IP=1,NP
            IF (KPART(IP).EQ.1.AND.NCAND.LT.1000) THEN
               NCAND=NCAND+1
               CENERGY(NCAND)=MAX(TKI(IP),0D0)*1000D0
               COSTH=CXTRCK*CXR(IP)+CYTRCK*CYR(IP)+
     &               CZTRCK*CZR(IP)
               CTHETA(NCAND)=ACOS(MAX(-1D0,MIN(1D0,COSTH)))
     &                        *57.29577951308232D0
               WRITE(69,502) NCASE,EVENTSEQ,EVENTZ,BEFORE,
     &                      CENERGY(NCAND),CTHETA(NCAND)
 502           FORMAT(I10,',',I10,4(',',ES20.12))
            END IF
         END DO
         PENDING=NCAND.GT.0
      END IF
'''
    assert base.count(anchor)==1;base=base.replace(anchor,save+anchor)
    (folder/'continuation.f').write_text(base)
    inp=(external/'fluka_inputs/paper_homogeneous/water_230/paper_water_230.inp').read_text()
    start=inp.index('* Dose in GeV/g');end=inp.index('RANDOMIZ',start)
    inp=inp[:start]+'USERDUMP       100.0      49.0       0.0       1.0                    ELCONT\n'+inp[end:]
    inp=inp.replace('1230008','1230227').replace('START       100000.0','START       200000.0')
    (folder/'continuation.inp').write_text(inp)
    fluka=Path('/home/xiaojin/Downloads/fluka4-5.2');env=os.environ.copy();env['FLUPRO']=str(fluka)
    for name,cmd in (
        ('compile',[str(fluka/'bin/fff'),'continuation.f']),
        ('link',[str(fluka/'bin/lfluka'),'-o',str(folder/'fluka_continuation'),'continuation.o']),
        ('run',[str(fluka/'bin/rfluka'),'-e',str(folder/'fluka_continuation'),'-M','1','continuation'])):
        write(folder/'status.json',{'complete':False,'stage':name})
        with (folder/f'{name}.log').open('w') as log:
            subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    write(folder/'status.json',{'complete':True,'histories':200000,'input_sha256':digest(folder/'continuation.inp'),
          'scorer_sha256':digest(folder/'continuation.f'),
          'limits':'Saved GENSTK candidate energies/directions matched to next beam-primary trajectory entrance. Reconstruction only used for identity matching, residual and ambiguity retained. Primary elastic events without following primary trajectory must be counted separately; they are not automatically zero-energy transitions.'})


if __name__=='__main__':main()
