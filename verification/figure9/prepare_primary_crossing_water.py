"""Matched Water230 primary plane-crossing scorer, no reconstructed energies."""
import os
import argparse
from pathlib import Path
import subprocess

from run_low_energy_stopping_audit import ROOT, write, digest

OUT = ROOT/'consistent_source_primary_audit/fluka_primary'
FLUKA = Path('/home/xiaojin/Downloads/fluka4-5.2')
PLANES = [6., 20., 28., 30., 31., 32., 32.4, 32.56, 32.7, 32.9, 33.2, 34.]


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--histories',type=int,default=20000)
    parser.add_argument('--seed',type=int,default=1230008)
    args=parser.parse_args()
    if args.histories!=20000 or args.seed!=1230008:
        OUT=OUT/f'n{args.histories}_seed{args.seed}'
    OUT.mkdir(parents=True, exist_ok=True)
    original = Path('/home/xiaojin/projects/github/BFPn_GPU/fluka_inputs/paper_homogeneous/water_230/paper_water_230.inp')
    text = original.read_text()
    edges = [0.]+PLANES+[40.]
    bodies = '\n'.join(f'RPP s{i:03d} -4 4 -4 4 {a:.8f} {b:.8f}' for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]), 1))
    text = text.replace('RPP target -4 4 -4 4 0.0 40', 'RPP target -4 4 -4 4 0.0 40\n'+bodies)
    text = text.replace('regTarg   5 +target', '\n'.join(f'r{i:03d}      5 +s{i:03d}' for i in range(1, len(edges))))
    text = text.replace('ASSIGNMAT     PWATER   regTarg', 'ASSIGNMAT     PWATER      r001      r013       1.0')
    start = text.index('* Dose in GeV/g')
    end = text.index('RANDOMIZ', start)
    text = text[:start]+'USERDUMP       100.0      49.0       0.0       0.0                    CROSSAUD\n'+text[end:]
    text = text.replace('START       100000.0', f'START    {float(args.histories):11.1f}')
    text = text.replace('1230008',str(args.seed))
    (OUT/'water_crossing.inp').write_text(text)
    scorer = r'''      SUBROUTINE MGDRAW ( ICODE, MREG )
      INCLUDE 'dblprc.inc'
      INCLUDE 'dimpar.inc'
      INCLUDE 'caslim.inc'
      INCLUDE 'trackr.inc'
      INTEGER ICODE, MREG, NEWREG, I, IP
      DOUBLE PRECISION XSCO, YSCO, ZSCO, RULL, EK
      DOUBLE PRECISION DEPTH(12)
      LOGICAL OPENED
      SAVE OPENED, DEPTH
      DATA OPENED /.FALSE./
      DATA DEPTH /6D0,20D0,28D0,30D0,31D0,32D0,32.4D0,
     & 32.56D0,32.7D0,32.9D0,33.2D0,34D0/
      RETURN
      ENTRY BXDRAW ( ICODE, MREG, NEWREG, XSCO, YSCO, ZSCO )
      IF (.NOT. OPENED) THEN
         OPEN(UNIT=67,FILE='PRIMARY_CROSSINGS.csv',STATUS='NEW')
         WRITE(67,'(A)') 'history,plane,depth_cm,energy_MeV,' //
     &    'weight,cos_depth,generation,particle,region,newregion'
         OPENED = .TRUE.
      END IF
      IF (ICODE.EQ.19 .AND. JTRACK.EQ.1 .AND. LTRACK.EQ.1
     &    .AND. CZTRCK.GT.0D0) THEN
         DO IP=1,12
            IF (ABS(ZSCO-DEPTH(IP)).LT.1D-7) THEN
               EK=MAX(ETRACK-0.9382720813D0,0D0)*1000D0
               WRITE(67,100) NCASE,IP,ZSCO,EK,WTRACK,CZTRCK,
     &                      LTRACK,JTRACK,MREG,NEWREG
 100           FORMAT(I10,',',I3,4(',',ES20.12),4(',',I6))
            END IF
         END DO
      END IF
      RETURN
      ENTRY EEDRAW ( ICODE )
      IF (OPENED) FLUSH(67)
      RETURN
      ENTRY ENDRAW ( ICODE, MREG, RULL, XSCO, YSCO, ZSCO )
      RETURN
      ENTRY SODRAW
      RETURN
      ENTRY USDRAW ( ICODE, MREG, XSCO, YSCO, ZSCO )
      RETURN
      END
'''
    (OUT/'crossing.f').write_text(scorer)
    env = os.environ.copy(); env['FLUPRO'] = str(FLUKA)
    for name, command in (
        ('compile', [str(FLUKA/'bin/fff'), 'crossing.f']),
        ('link', [str(FLUKA/'bin/lfluka'), '-o', str(OUT/'fluka_crossing'), 'crossing.o']),
        ('run', [str(FLUKA/'bin/rfluka'), '-e', str(OUT/'fluka_crossing'), '-M', '1', 'water_crossing'])):
        write(OUT/'status.json', {'complete': False, 'stage': name})
        with (OUT/f'{name}.log').open('w') as log:
            subprocess.run(command, cwd=OUT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    write(OUT/'status.json', {'complete': True, 'histories': args.histories, 'seed':args.seed, 'planes_cm': PLANES,
          'scorer_sha256': digest(OUT/'crossing.f'), 'input_sha256': digest(OUT/'water_crossing.inp')})


if __name__ == '__main__':
    main()
