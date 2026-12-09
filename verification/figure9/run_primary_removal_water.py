"""Independent current-table vs FLUKA primary nuclear-event rate audit.

Use unsegmented original water geometry. Track-length energy allocation is
reconstructed, so retain endpoint allocation as a separate systematic control.
"""
import os
from pathlib import Path
import subprocess

from build_consistent_angle_source import OUT
from run_low_energy_stopping_audit import write,digest


def main():
    folder=OUT/'fluka_removal_usdraw';folder.mkdir(exist_ok=True)
    external=Path('/home/xiaojin/projects/github/BFPn_GPU')
    text=(external/'fluka_inputs/a4_fit/mgdraw_primary_removal_track_split.f').read_text()
    text=text.replace('NHIST=100000','NHIST=200000')
    text=text.replace('#ifdef PAPERGRID\n','').replace('#else\n      PARAMETER (EMIN=0.0D0, EMAX=259.0D0)\n#endif','')
    (folder/'removal.f').write_text(text)
    inp=(external/'fluka_inputs/paper_homogeneous/water_230/paper_water_230.inp').read_text()
    start=inp.index('* Dose in GeV/g');end=inp.index('RANDOMIZ',start)
    inp=inp[:start]+'USERDUMP       100.0      49.0       0.0       1.0                    REMAUD\n'+inp[end:]
    inp=inp.replace('START       100000.0','START       200000.0').replace('1230008','1230077')
    (folder/'water_removal.inp').write_text(inp)
    fluka=Path('/home/xiaojin/Downloads/fluka4-5.2')
    env=os.environ.copy();env['FLUPRO']=str(fluka)
    for name,cmd in (
        ('compile',[str(fluka/'bin/fff'),'removal.f']),
        ('link',[str(fluka/'bin/lfluka'),'-o',str(folder/'fluka_removal'),'removal.o']),
        ('run',[str(fluka/'bin/rfluka'),'-e',str(folder/'fluka_removal'),'-M','1','water_removal'])):
        write(folder/'status.json',{'complete':False,'stage':name})
        with (folder/f'{name}.log').open('w') as log:
            subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    import numpy as np
    scored=np.genfromtxt(folder/'water_removal001_PRIMARY_REMOVAL.csv',delimiter=',',names=True)
    assert scored['inelastic_101_count'].sum()>1000
    assert scored['elastic_100_count'].sum()>1000
    write(folder/'status.json',{'complete':True,'histories':200000,'input_sha256':digest(folder/'water_removal.inp'),
          'scorer_sha256':digest(folder/'removal.f'),
          'definition':'ICODE100 elastic nuclear events and ICODE101 inelastic, JTRACK1 LTRACK1. Event rate not automatically the primary removal hazard; paired survival must decide which events terminate primary history.'})


if __name__=='__main__':main()
