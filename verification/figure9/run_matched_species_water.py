"""Same-run total, BEAMPART and all-proton absolute dose; no scale fitting."""
import importlib.util
import os
from pathlib import Path
import subprocess

import numpy as np

from build_consistent_angle_source import OUT
from run_low_energy_stopping_audit import write,digest


def main():
    folder=OUT/'fluka_matched_dose';folder.mkdir(exist_ok=True)
    external=Path('/home/xiaojin/projects/github/BFPn_GPU')
    source=external/'fluka_inputs/paper_homogeneous/water_230/paper_water_230.inp'
    inp=source.read_text()
    extra='''USRBIN          10.0      DOSE     -57.0       4.0       4.0      40.0DoseProt
USRBIN          -4.0      -4.0       0.0         1         1      4000&
AUXSCORE      USRBIN  PROTON         0.0  DoseProt  DoseProt
'''
    inp=inp.replace('RANDOMIZ',extra+'RANDOMIZ')
    inp=inp.replace('1230008','1230199').replace('START       100000.0','START       200000.0')
    (folder/'matched.inp').write_text(inp)
    fluka=Path('/home/xiaojin/Downloads/fluka4-5.2');env=os.environ.copy();env['FLUPRO']=str(fluka)
    env['PATH']=str(fluka/'bin')+os.pathsep+env.get('PATH','')
    completed=(folder/'matched001.out').exists() and 'Total CPU time used to follow all primary particles' in (folder/'matched001.out').read_text()
    if not completed:
        with (folder/'run.log').open('w') as log:
            write(folder/'status.json',{'complete':False,'stage':'fluka'})
            subprocess.run([str(fluka/'bin/rfluka'),'-M','1','matched'],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    spec=importlib.util.spec_from_file_location('fluka_parser',external/'scripts/process_fluka_paper_outputs.py')
    parser=importlib.util.module_from_spec(spec);spec.loader.exec_module(parser)
    profiles={};meta={}
    with (folder/'processing.log').open('w') as log:
        for unit,name in ((51,'total'),(52,'beam_primary'),(57,'all_protons')):
            base=folder/f'sum{unit}'
            for command in (
                [str(fluka/'bin/fluprocess.py'),'usbsuw',str(base),str(folder/f'matched001_fort.{unit}')],
                [str(fluka/'bin/fluprocess.py'),'usbrea',str(base)+'.lis',str(base)+'.bnn']):
                subprocess.run(command,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            x,dose,errors=parser.parse_usrbin_lis(Path(str(base)+'.lis'))
            # Existing parser xy-integrates the DOSE, units GeV/g * cm².
            profiles[name]=dose*1000
            meta[name]={'peak':float(profiles[name].max()),'integral_MeV':float(profiles[name].sum()*.01),
                        'lis_sha256':digest(Path(str(base)+'.lis'))}
    profiles['secondary_protons']=profiles['all_protons']-profiles['beam_primary']
    profiles['nonproton_remainder']=profiles['total']-profiles['all_protons']
    np.testing.assert_allclose(profiles['beam_primary']+profiles['secondary_protons']+profiles['nonproton_remainder'],profiles['total'],atol=1e-13)
    for name in ('secondary_protons','nonproton_remainder'):
        meta[name]={'peak':float(profiles[name].max()),'integral_MeV':float(profiles[name].sum()*.01),
                    'minimum':float(profiles[name].min()),'peak_depth_cm':float(x[profiles[name].argmax()])}
    np.savetxt(folder/'matched_dose_MeV_per_cm.csv',np.column_stack((x,*profiles.values())),delimiter=',',
               header='depth_cm,'+','.join(profiles),comments='')
    write(folder/'summary.json',{'complete':True,'histories':200000,'profiles':meta,
          'units':'MeV/cm per incident, raw DOSE xy-integrated by exact bin area then *1000*rho, water rho1; no scale fit.',
          'limits':'Same seed/run for all three scorers; secondary proton and nonproton are differences of raw scores, with no independently estimated difference uncertainty. Nonproton remainder is deposition by all other scorer species, not nuclear-event residual or an energy source to add to the transport equation.'})
    write(folder/'status.json',{'complete':True,'histories':200000,'input_sha256':digest(folder/'matched.inp')})


if __name__=='__main__':main()
