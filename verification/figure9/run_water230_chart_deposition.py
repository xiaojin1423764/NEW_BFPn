#!/usr/bin/env python3
"""Score FLUKA proton deposition by primary-101 birth energy and chart membership."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from run_water230_full_fine_t import ROOT, digest, write
from run_water230_peak_species import EXISTING, EXTERNAL
from run_water230_source_lineage import FLUKA, scorer

LINEAGE = ROOT/'results/water230-source-lineage-20261215/recoil_events'
SEEDS = (1230281, 2230281, 3230281)
BINS = {51:'total', 52:'beam_primary', 57:'all_protons',
        81:'chart', 82:'backward', 83:'outside_chart', 84:'cutoff',
        85:'remaining_protons', 86:'primary101'}
TALLY_NAMES = {51:'DoseTot',52:'DosePrim',57:'DoseProt',
               81:'P101Chart',82:'P101Back',83:'P101Wide',84:'P101Low',85:'ProRest',86:'P101All'}


def replace(s, old, new):
    assert s.count(old)==1, old
    return s.replace(old,new)


def hooks(histories, acceptance_half_width=1):
    if acceptance_half_width not in (1, 2):
        raise ValueError('Expected birth acceptance half-width 1 or 2')
    base,stack=scorer(histories,True).split('\n      SUBROUTINE STUPRF ',1)
    common='''      INTEGER BCASE, BCODE
      DOUBLE PRECISION BX, BY, BZ
      COMMON /P101EV/ BX, BY, BZ, BCASE, BCODE
      SAVE /P101EV/
'''
    base=replace(base,"      INCLUDE 'genstk.inc'\n", "      INCLUDE 'genstk.inc'\n"+common)
    base=replace(base,'      ENTRY SODRAW\n      RETURN','''      ENTRY SODRAW
      BCASE=-1
      BCODE=-1
      RETURN''')
    base=replace(base,'         EV=EV+1','''         BCASE=NCASE
         BCODE=ICODE
         BX=XSCO
         BY=YSCO
         BZ=ZSCO
         EV=EV+1''')
    stack='      SUBROUTINE STUPRF '+stack
    stack=replace(stack,"      INCLUDE 'genstk.inc'\n", "      INCLUDE 'genstk.inc'\n"+common+'''
      INTEGER BGRP
      LOGICAL TAGOPEN
      SAVE TAGOPEN
      DATA TAGOPEN/.FALSE./
''')
    stack=replace(stack,'      IF (IJ.EQ.1.AND.LTRACK.EQ.1.AND.MREG.EQ.2.AND.', '''*     Preserve a cohort on a continuation. A new particle never inherits
*     the parent's direct-birth cohort, including later cascade protons.
      IF (NPPRMR.EQ.0) ISPARK(MKBMX2-2,NPFLKA)=0
      IF (NPPRMR.EQ.0.AND.IJ.EQ.1.AND.JTRACK.EQ.1.AND.
     &    LTRACK.EQ.1.AND.MREG.EQ.2.AND.ILOFLK(NPFLKA).EQ.1.AND.
     &    NCASE.EQ.BCASE.AND.BCODE.EQ.101.AND.
     &    XX.EQ.BX.AND.YY.EQ.BY.AND.ZZ.EQ.BZ) THEN
         IF (TKEFLK(NPFLKA).LT.0.001D0) THEN
            BGRP=4
         ELSE IF (TZFLK(NPFLKA).LE.0D0) THEN
            BGRP=2
         ELSE IF (ABS(TXFLK(NPFLKA)).GT.TZFLK(NPFLKA).OR.
     &            ABS(TYFLK(NPFLKA)).GT.TZFLK(NPFLKA)) THEN
            BGRP=3
         ELSE
            BGRP=1
         END IF
         ISPARK(MKBMX2-2,NPFLKA)=BGRP
         IF (.NOT.TAGOPEN) THEN
            OPEN(UNIT=74,FILE='BIRTH_COHORT.csv',STATUS='NEW')
            WRITE(74,'(A)') 'history,trackid,cohort,T_MeV'
            TAGOPEN=.TRUE.
         END IF
         WRITE(74,511) NCASE,ISPARK(MKBMX2,NPFLKA),BGRP,
     &                 TKEFLK(NPFLKA)*1000D0
 511     FORMAT(I10,2(',',I10),',',ES21.13)
      END IF
      IF (IJ.EQ.1.AND.LTRACK.EQ.1.AND.MREG.EQ.2.AND.''')
    if acceptance_half_width == 2:
        stack=replace(stack,'GT.TZFLK(NPFLKA).OR.', 'GT.2D0*TZFLK(NPFLKA).OR.')
        stack=replace(stack,'GT.TZFLK(NPFLKA)) THEN', 'GT.2D0*TZFLK(NPFLKA)) THEN')
    base=replace(base,"         WRITE(73,'(A)') 'history,trackid,ltrack,x,y,z'",'''         WRITE(73,'(A)') 'history,trackid,ltrack,x,y,z,cohort' ''')
    base=replace(base,'''     &                 YTRACK(0),ZTRACK(0)
 505     FORMAT(I10,2(',',I10),3(',',ES21.13))''','''     &                 YTRACK(0),ZTRACK(0),ISPUSR(MKBMX2-2)
 505     FORMAT(I10,2(',',I10),3(',',ES21.13),',',I10)''')
    com='''
      DOUBLE PRECISION FUNCTION COMSCW (IJ,XA,YA,ZA,MREG,RULL,
     &                                  LLO,ICALL)
      INCLUDE 'dblprc.inc'
      INCLUDE 'dimpar.inc'
      INCLUDE 'scohlp.inc'
      INCLUDE 'trackr.inc'
      INCLUDE 'usrbin.inc'
      INTEGER IJ, MREG, LLO, ICALL, C
      DOUBLE PRECISION XA, YA, ZA, RULL
      CHARACTER*10 NAME
      COMSCW=ONEONE
      LSCZER=.FALSE.
      IF (ISCRNG.NE.1) RETURN
      NAME=TITUSB(JSCRNG)
      C=0
      IF (JTRACK.EQ.1.AND.LTRACK.GT.1) C=ISPUSR(MKBMX2-2)
      IF (NAME.EQ.'P101Chart') THEN
         LSCZER=C.NE.1
      ELSE IF (NAME.EQ.'P101Back') THEN
         LSCZER=C.NE.2
      ELSE IF (NAME.EQ.'P101Wide') THEN
         LSCZER=C.NE.3
      ELSE IF (NAME.EQ.'P101Low') THEN
         LSCZER=C.NE.4
      ELSE IF (NAME.EQ.'ProRest') THEN
         LSCZER=C.NE.0
      ELSE IF (NAME.EQ.'P101All') THEN
         LSCZER=C.LT.1.OR.C.GT.4
      END IF
      RETURN
      END
'''
    return base+'\n'+stack+com


def deck(seed,histories):
    inp=(EXISTING/'matched.inp').read_text()
    inp,n=re.subn(r'(?m)^(RANDOMIZ\s+1\.0\s+)1230199$',rf'\g<1>{seed}',inp)
    assert n==1
    rows=['USERDUMP       100.0      49.0       0.0       1.0                    ELCONT',
          'USERWEIG       0.0       0.0       0.0       0.0       0.0       3.0']
    for unit in range(81,87):
        name=TALLY_NAMES[unit]
        rows.extend([f'USRBIN          10.0      DOSE     -{unit}.0       4.0       4.0      40.0{name}',
            'USRBIN          -4.0      -4.0       0.0         1         1      4000&',
            f'AUXSCORE      USRBIN  PROTON         0.0{name:>10}{name:>10}'])
    return replace(inp,'START       200000.0','\n'.join([*rows,f'START       {histories}.0']))


def audit_tracks(out,seed,acceptance_half_width=1):
    def load(d,k):
        return np.loadtxt(d/f'lineage001_{k}.csv',delimiter=',',skiprows=1,ndmin=2)
    ev,st,starts,tag=(load(out,k) for k in ('NUCLEAR_EVENTS','STACK_PROTONS','TRANSPORT_START','BIRTH_COHORT'))
    old=LINEAGE/str(seed)
    for name,p in [('NUCLEAR_EVENTS',ev),('STACK_PROTONS',st),('TRANSPORT_START',starts[:,:6])]:
        np.testing.assert_array_equal(p,load(old,name)[:len(p)])
    match={(int(row[0]),*row[4:7]):int(row[2]) for row in ev}
    primary=np.array([r[2]==0 and match.get((int(r[0]),*r[5:8]))==101 for r in st])
    direct=st[primary]
    low=direct[:,8]<1
    x,y,z=direct[:,10:13].T
    limit=acceptance_half_width*z
    groups=np.where(low,4,np.where(z<=0,2,np.where((abs(x)>limit)|(abs(y)>limit),3,1)))
    want=np.column_stack([direct[:,0],direct[:,4],groups,direct[:,8]])
    np.testing.assert_array_equal(tag,want)
    expected={(int(r[0]),int(r[1])):int(r[2]) for r in tag}
    np.testing.assert_array_equal(starts[:,6],[expected.get((int(r[0]),int(r[1])),0) for r in starts])
    assert np.count_nonzero(starts[:,6])==len(tag)
    return {BINS[80+j]:int(np.sum(groups==j)) for j in range(1,5)}


def binary_dose(path,name,depth_bins=4000):
    # Native FLUKA 4-5.2, GNU Fortran record markers and a single USRBIN.
    b=path.read_bytes()
    cursor=0
    def read(n):
        nonlocal cursor
        assert struct.unpack_from('<i',b,cursor)==(n,)
        assert struct.unpack_from('<i',b,cursor+n+4)==(n,)
        result=b[cursor+4:cursor+4+n]
        cursor+=n+8
        return result
    read(128)
    h=read(86)
    assert h[4:14].decode('ascii').strip()==name
    dose=np.frombuffer(read(depth_bins*4),dtype='<f4').astype(float)*64_000.
    assert cursor==len(b)
    return dose


def run_one(work,seed,histories,acceptance_half_width=1):
    out=work/str(seed)
    out.mkdir(parents=True)
    (out/'lineage.inp').write_text(deck(seed,histories))
    (out/'lineage.f').write_text(hooks(histories,acceptance_half_width))
    env=dict(os.environ,FLUPRO=str(FLUKA),PATH=str(FLUKA/'bin')+os.pathsep+os.environ.get('PATH',''))
    def run(args,log):
        subprocess.run([str(FLUKA/'bin'/args[0]),*args[1:]],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for stage,args in [('compile',['fff','lineage.f']),('link',['lfluka','-o','lineage_solver','lineage.o']),
        ('run',['rfluka','-e',str(out/'lineage_solver'),'-M','1','lineage'])]:
        with (out/f'{stage}.log').open('w') as log:
            run(args,log)
    report=(out/'lineage001.out').read_text()
    assert 'Total CPU time used to follow all primary particles' in report
    counts=audit_tracks(out,seed,acceptance_half_width)
    spec=importlib.util.spec_from_file_location('fluka_parser',EXTERNAL/'scripts/process_fluka_paper_outputs.py')
    parser=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    scores={}
    depth=None
    with (out/'processing.log').open('w') as log:
        for unit,name in BINS.items():
            tag=f'sum{unit}'
            run(['fluprocess.py','usbsuw',tag,f'lineage001_fort.{unit}'],log)
            run(['fluprocess.py','usbrea',tag+'.lis',tag+'.bnn'],log)
            x,dose,_=parser.parse_usrbin_lis(out/(tag+'.lis'))
            if depth is not None:
                np.testing.assert_array_equal(x,depth)
            depth=x
            scores[name]=binary_dose(out/f'lineage001_fort.{unit}',TALLY_NAMES[unit])
            np.testing.assert_allclose(scores[name],dose*1000.,rtol=5.1e-5,atol=1e-10)
    assert depth.shape==(4000,) and all(np.isfinite(a).all() and a.min()>=0 for a in scores.values())
    split=scores['chart']+scores['backward']+scores['outside_chart']+scores['cutoff']
    # Independent single-precision USRBIN outputs may round independently.
    np.testing.assert_allclose(split,scores['primary101'],rtol=3e-7,atol=2e-9)
    np.testing.assert_allclose(scores['primary101']+scores['remaining_protons'],scores['all_protons'],rtol=3e-7,atol=2e-9)
    scores['other_protons']=scores['all_protons']-scores['beam_primary']
    scores['other_protons_unmatched']=scores['remaining_protons']-scores['beam_primary']
    assert scores['other_protons_unmatched'].min()>=-1e-7
    assert all(scores[k].sum()>0 for k in ('chart','backward','outside_chart','cutoff'))
    np.savetxt(out/'dose.csv',np.column_stack([depth,*scores.values()]),comments='',delimiter=',',
        header=','.join(['depth_cm',*scores]))
    write(out/'status.json',dict(seed=seed,histories=histories,birth_counts=counts,acceptance_half_width=acceptance_half_width,
        dose_sha256=digest(out/'dose.csv'), inputs={k:digest(out/k) for k in ('lineage.inp','lineage.f','lineage_solver')},
        original_track_log_identical=True,total_dose_MeV_per_incident={k:float(a.sum()*.01) for k,a in scores.items()}))
    print(f'Completed seed {seed}: {counts}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--acceptance-half-width',type=int,choices=(1,2),default=1)
    a=p.parse_args()
    seeds=SEEDS[:1] if a.pilot else SEEDS
    with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
        list(pool.map(lambda seed:run_one(a.out.resolve(),seed,5000 if a.pilot else 200000,a.acceptance_half_width),seeds))


if __name__=='__main__':
    main()
