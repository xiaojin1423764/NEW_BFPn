"""Independent monoenergetic thin-foil FLUKA audit; never changes solver inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'local_coefficient_audit' / 'exact_mass'
FLUKA = Path('/home/xiaojin/Downloads/fluka4-5.2')

SCORER = r'''      SUBROUTINE MGDRAW ( ICODE, MREG )
      INCLUDE 'dblprc.inc'
      INCLUDE 'dimpar.inc'
      INCLUDE 'caslim.inc'
      INCLUDE 'trackr.inc'
      INCLUDE 'flkstk.inc'
      INCLUDE 'paprop.inc'
      INTEGER ICODE,MREG,NEWREG,I,N100,N101,N103,NOTHER,NEXIT
      DOUBLE PRECISION XSCO,YSCO,ZSCO,RULL,PATH,DEP,EIN,EOUT
      DOUBLE PRECISION UX,UY,UZ,VX,VY,VZ,ZOUT,WOUT
      LOGICAL OPENED
      SAVE PATH,DEP,EIN,EOUT,UX,UY,UZ,VX,VY,VZ,ZOUT,WOUT
      SAVE N100,N101,N103,NOTHER,NEXIT,OPENED
      DATA OPENED/.FALSE./
      IF(JTRACK.NE.1.OR.LTRACK.NE.1.OR.MREG.NE.2) RETURN
      PATH=PATH+CTRACK
      DO I=1,MTRACK
         DEP=DEP+DTRACK(I)*1000D0
      END DO
      RETURN
      ENTRY SODRAW
      PATH=0D0
      DEP=0D0
      EOUT=-1D0
      VX=0D0
      VY=0D0
      VZ=0D0
      ZOUT=-1D0
      WOUT=0D0
      N100=0
      N101=0
      N103=0
      NOTHER=0
      NEXIT=0
      EIN=TKEFLK(NPFLKA)*1000D0
      UX=TXFLK(NPFLKA)
      UY=TYFLK(NPFLKA)
      UZ=TZFLK(NPFLKA)
      RETURN
      ENTRY BXDRAW ( ICODE,MREG,NEWREG,XSCO,YSCO,ZSCO )
      IF(JTRACK.NE.1.OR.LTRACK.NE.1.OR.MREG.NE.2) RETURN
      IF(ICODE.NE.19) RETURN
      NEXIT=NEXIT+1
      IF(NEXIT.NE.1) RETURN
      EOUT=MAX(ETRACK-AM(1),0D0)*1000D0
      VX=CXTRCK
      VY=CYTRCK
      VZ=CZTRCK
      ZOUT=ZSCO
      WOUT=WTRACK
      RETURN
      ENTRY USDRAW ( ICODE,MREG,XSCO,YSCO,ZSCO )
      IF(JTRACK.NE.1.OR.LTRACK.NE.1.OR.MREG.NE.2) RETURN
      IF(ICODE.EQ.100) THEN
         N100=N100+1
      ELSE IF(ICODE.EQ.101) THEN
         N101=N101+1
      ELSE IF(ICODE.EQ.103) THEN
         N103=N103+1
      ELSE
         NOTHER=NOTHER+1
      END IF
      RETURN
      ENTRY ENDRAW ( ICODE,MREG,RULL,XSCO,YSCO,ZSCO )
      RETURN
      ENTRY EEDRAW ( ICODE )
      IF(.NOT.OPENED) THEN
         OPEN(UNIT=67,FILE='LOCAL.csv',STATUS='NEW')
         WRITE(67,'(A)') 'history,energy_in,energy_out,path_cm,' //
     &    'continuous_MeV,ux,uy,uz,vx,vy,vz,z_out,weight,' //
     &    'elastic100,inelastic101,delta103,other,n_exit'
         OPENED=.TRUE.
      END IF
      WRITE(67,100) NCASE,EIN,EOUT,PATH,DEP,UX,UY,UZ,VX,VY,VZ,
     &              ZOUT,WOUT,N100,N101,N103,NOTHER,NEXIT
 100  FORMAT(I10,12(',',ES22.14),5(',',I8))
      RETURN
      END
'''


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def card(name, values=(), sdum=''):
    return f'{name:<10}' + ''.join(f'{v:>10}' for v in values) + ' ' * (10 * (6-len(values))) + sdum + '\n'


def input_text(energy, thickness, histories, seed, material='water'):
    if material=='water':
        materials=(card('MATERIAL', ['0','0','1','0','0','0'],'PWATER')
                   +card('COMPOUND',['-0.1111','HYDROGEN','-0.8889','OXYGEN'],'PWATER'))
        name='PWATER'
    else:
        # Match the existing FLUKA PBONE reference composition and density.
        template=(ROOT/'fluka_unrestricted_stopping/paper_bone_230_primary_stopping.inp').read_text()
        materials=''.join(line+'\n' for line in template.splitlines()
                          if line.startswith(('MATERIAL','COMPOUND')))
        name='PBONE'
    return ('TITLE\nIndependent local PWATER moments, monoenergetic pencil beam\n'
            + card('DEFAULTS', sdum='HADROTHE')
            + card('BEAM', [f'{-energy/1000:g}', '0', '0', '0', '0', '1'], 'PROTON')
            + card('BEAMPOS', ['0', '0', '0'])
            + card('GEOBEGIN', sdum='COMBNAME')
            + '  0 0\nRPP world -100 100 -100 100 -100 100\n'
            + f'RPP foil -4 4 -4 4 0 {thickness:g}\nEND\n'
            + 'regBH 5 +world -foil\nwater 5 +foil\nEND\nGEOEND\n'
            + materials
            + card('ASSIGNMAT', [name, 'water'])
            + card('ASSIGNMAT', ['BLCKHOLE', 'regBH'])
            + card('USERDUMP', ['100', '49', '0', '1'], 'LOCAL')
            + card('RANDOMIZ', ['1', str(seed)])
            + card('START', [str(histories)]) + 'STOP\n')


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--energies', nargs='+', type=float, default=[25,100,230])
    p.add_argument('--thicknesses', nargs='+', type=float, default=[.001,.005,.02])
    p.add_argument('--seeds', nargs='+', type=int, default=[1231207,2231207])
    p.add_argument('--histories', type=int, default=50000)
    p.add_argument('--material', choices=['water','bone'], default='water')
    args = p.parse_args()
    audit_out=OUT if args.material=='water' else OUT/'bone'
    audit_out.mkdir(exist_ok=True, parents=True)
    source = audit_out/'local.f'
    if source.exists():
        assert source.read_text() == SCORER, 'Scorer changed: use a new audit directory'
    source.write_text(SCORER)
    env = dict(os.environ, FLUPRO=str(FLUKA))
    binary = audit_out/'fluka_local'
    for stage, cmd in [('compile',[str(FLUKA/'bin/fff'),'local.f']),
                       ('link',[str(FLUKA/'bin/lfluka'),'-o',str(binary),'local.o'])]:
        with (audit_out/f'{stage}.log').open('w') as log:
            subprocess.run(cmd,cwd=audit_out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for e in args.energies:
        for t in args.thicknesses:
            for seed in args.seeds:
                folder = audit_out/f'e{e:g}_t{t:g}_n{args.histories}_s{seed}'
                folder.mkdir(exist_ok=True)
                text = input_text(e,t,args.histories,seed,args.material)
                status = folder/'status.json'
                if status.exists() and json.loads(status.read_text()).get('complete'):
                    assert (folder/'local.inp').read_text() == text
                    assert json.loads(status.read_text())['scorer_sha256'] == digest(source)
                    continue
                assert not (folder/'local001_LOCAL.csv').exists(), 'Incomplete run needs a new directory'
                (folder/'local.inp').write_text(text)
                cmd = [str(FLUKA/'bin/rfluka'),'-e',str(binary),'-M','1','local']
                write(folder/'manifest.json',{'energy_MeV':e,'thickness_cm':t,'histories':args.histories,
                    'material':args.material,
                    'seed':seed,'command':cmd,'scorer_sha256':digest(source),
                    'input_sha256':digest(folder/'local.inp'),'binary_sha256':digest(binary),
                    'fluka_version':'4-5.2','scope':'thin-foil local moments, no solver/IDD fitting'})
                print('Start',folder.name,flush=True)
                start=time.monotonic()
                with (folder/'run.log').open('w') as log:
                    subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                import numpy as np
                a=np.genfromtxt(folder/'local001_LOCAL.csv',delimiter=',',names=True)
                assert len(a)==args.histories and len(np.unique(a['history']))==args.histories
                np.testing.assert_allclose(a['energy_in'],e,atol=1e-8,rtol=0)
                np.testing.assert_allclose(a['uz'],1,atol=1e-12,rtol=0)
                assert np.isfinite(a.view(float)).all()
                write(status,{'complete':True,'seconds':time.monotonic()-start,'scorer_sha256':digest(source),
                              'csv_sha256':digest(folder/'local001_LOCAL.csv')})
                print('Finish',folder.name,flush=True)


if __name__=='__main__':
    main()
