"""Tag beam-primary plane spectra by preceding nuclear/delta-ray events."""
import os
from pathlib import Path
import subprocess

from build_consistent_angle_source import OUT
from run_low_energy_stopping_audit import write,digest


def main():
    folder=OUT/'fluka_primary_tagged';folder.mkdir(exist_ok=True)
    base=OUT/'fluka_primary/n200000_seed1230039'
    source=(base/'crossing.f').read_text()
    source=source.replace("      INCLUDE 'trackr.inc'","      INCLUDE 'trackr.inc'\n      INCLUDE 'genstk.inc'")
    source=source.replace('      DOUBLE PRECISION DEPTH(12)',
        '      DOUBLE PRECISION DEPTH(12), ELEAD, ESUM\n'
        '      INTEGER N100,N101,N103,LASTCASE\n'
        '      LOGICAL EVENTOPEN\n'
        '      SAVE N100,N101,N103,LASTCASE,EVENTOPEN\n'
        '      DATA N100/0/,N101/0/,N103/0/,LASTCASE/-1/\n'
        '      DATA EVENTOPEN/.FALSE./')
    reset='''      IF (NCASE.NE.LASTCASE) THEN
         LASTCASE=NCASE
         N100=0
         N101=0
         N103=0
      END IF
'''
    source=source.replace('      IF (.NOT. OPENED) THEN',reset+'      IF (.NOT. OPENED) THEN',1)
    source=source.replace("'weight,cos_depth,generation,particle,region,newregion'", "'weight,cos_depth,generation,particle,region,newregion,' //\n     &    'prior_elastic100,prior_inelastic101,prior_delta103'")
    source=source.replace('LTRACK,JTRACK,MREG,NEWREG','LTRACK,JTRACK,MREG,NEWREG,N100,N101,N103')
    source=source.replace("4(',',I6)","7(',',I6)")
    anchor='      ENTRY USDRAW ( ICODE, MREG, XSCO, YSCO, ZSCO )\n      RETURN'
    events='''      ENTRY USDRAW ( ICODE, MREG, XSCO, YSCO, ZSCO )
'''+reset+'''      IF (JTRACK.NE.1.OR.LTRACK.NE.1) RETURN
      IF (.NOT.EVENTOPEN) THEN
         OPEN(UNIT=68,FILE='PRIMARY_EVENTS.csv',STATUS='NEW')
         WRITE(68,'(A)') 'history,icode,z_cm,incoming_energy_MeV,' //
     &    'highest_outgoing_proton_MeV,ordinary_energy_sum_MeV'
         EVENTOPEN=.TRUE.
      END IF
      IF (ICODE.EQ.100) N100=N100+1
      IF (ICODE.EQ.101) N101=N101+1
      IF (ICODE.EQ.103) N103=N103+1
      IF (ICODE.EQ.100.OR.ICODE.EQ.101.OR.ICODE.EQ.103) THEN
         EK=MAX(ETRACK-0.9382720813D0,0D0)*1000D0
         ELEAD=-1D0
         ESUM=0D0
         DO I=1,NP
            ESUM=ESUM+MAX(TKI(I),0D0)*1000D0
            IF (KPART(I).EQ.1) ELEAD=MAX(ELEAD,TKI(I)*1000D0)
         END DO
         WRITE(68,200) NCASE,ICODE,ZSCO,EK,ELEAD,ESUM
 200     FORMAT(I10,',',I5,4(',',ES20.12))
      END IF
      RETURN'''
    assert source.count(anchor)==1;source=source.replace(anchor,events)
    (folder/'tagged.f').write_text(source)
    inp=(base/'water_crossing.inp').read_text().replace('0.0       0.0                    CROSSAUD','0.0       1.0                    CROSSAUD')
    assert '0.0       1.0                    CROSSAUD' in inp
    inp=inp.replace('1230039','1230111')
    (folder/'tagged.inp').write_text(inp)
    fluka=Path('/home/xiaojin/Downloads/fluka4-5.2');env=os.environ.copy();env['FLUPRO']=str(fluka)
    for name,cmd in (
        ('compile',[str(fluka/'bin/fff'),'tagged.f']),
        ('link',[str(fluka/'bin/lfluka'),'-o',str(folder/'fluka_tagged'),'tagged.o']),
        ('run',[str(fluka/'bin/rfluka'),'-e',str(folder/'fluka_tagged'),'-M','1','tagged'])):
        write(folder/'status.json',{'complete':False,'stage':name})
        with (folder/f'{name}.log').open('w') as log:
            subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    import numpy as np
    a=np.genfromtxt(folder/'tagged001_PRIMARY_EVENTS.csv',delimiter=',',names=True)
    assert (a['icode']==100).sum()>1000 and (a['icode']==101).sum()>1000
    write(folder/'status.json',{'complete':True,'histories':200000,'input_sha256':digest(folder/'tagged.inp'),
          'scorer_sha256':digest(folder/'tagged.f'),'seed':1230111})


if __name__=='__main__':main()
