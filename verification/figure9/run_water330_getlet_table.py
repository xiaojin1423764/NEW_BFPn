#!/usr/bin/env python3
"""Export FLUKA PWATER GETLET continuously through the 700-group sweep domain."""
import json, os, re, subprocess
from pathlib import Path
import numpy as np
from run_water230_full_fine_t import digest
from run_water230_source_lineage import FLUKA

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/water330-energy-sweep-20261228/fluka/water330_GETLET'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    base=ROOT/'fluka_unrestricted_stopping/water'
    f=(base/'mgdraw_water_getlet.f').read_text()
    old='EMEV = 1.0D0 + 259.0D0 * DBLE(IP) / 10000.0D0'
    assert f.count(old)==1
    f=f.replace(old,'EMEV = 1.0D0 + 362.6D0 * DBLE(IP) / 10000.0D0')
    (OUT/'mgdraw_water_getlet.f').write_text(f)
    inp=(base/'paper_water_230_stopping.inp').read_text()
    line,=[x for x in inp.splitlines() if x.startswith('BEAM ')]
    beam=line[:10]+f'{-330/1000:10.4f}'+f'{-0.001:10.7f}'+line[30:]
    inp=inp.replace(line,beam)
    inp,n=re.subn(r'(?m)^(RANDOMIZ\s+1\.0\s+)\d+$',r'\g<1>1330331',inp); assert n==1
    (OUT/'getlet.inp').write_text(inp)
    env=dict(os.environ,FLUPRO=str(FLUKA),PATH=str(FLUKA/'bin')+os.pathsep+os.environ.get('PATH',''))
    for stage,args in [('compile',['fff','mgdraw_water_getlet.f']),('link',['lfluka','-o','getlet_solver','mgdraw_water_getlet.o']),
                       ('run',['rfluka','-e',str(OUT/'getlet_solver'),'-M','1','getlet'])]:
        with (OUT/f'{stage}.log').open('w') as log:
            subprocess.run([str(FLUKA/'bin'/args[0]),*args[1:]],cwd=OUT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    raw=OUT/'PWATER_GETLET.csv'
    if not raw.exists():
        found=list(OUT.glob('*PWATER_GETLET.csv'))
        if len(found)!=1: raise RuntimeError(f'Cannot locate GETLET output: {found}')
        raw=found[0]
    a=np.genfromtxt(raw,delimiter=',',names=True)
    assert len(a)==10001 and abs(a['energy_MeV'][-1]-363.6)<1e-10
    assert np.all(a['stopping_MeV_per_cm']>0) and np.isfinite(a['stopping_MeV_per_cm']).all()
    target=OUT/'water330_PWATER_GETLET.csv'
    np.savetxt(target,np.column_stack([a['energy_MeV'],a['stopping_MeV_per_cm'],a['unrestricted_LET_keV_per_um_per_g_cm3']]),
               delimiter=',',comments='',header='energy_MeV,stopping_MeV_per_cm,unrestricted_LET_keV_per_um_per_g_cm3',fmt='%.12E')
    (OUT/'manifest.json').write_text(json.dumps({'material':'PWATER','energy_min_MeV':1.0,'energy_max_MeV':363.6,
      'samples':10001,'beam_card_MeV':330,'beam_sigma_MeV':1,'source_f':digest(OUT/'mgdraw_water_getlet.f'),
      'input':digest(OUT/'getlet.inp'),'table_sha256':digest(target),'definition':'FLUKA GETLET(1, kinetic energy, momentum, 0, material 26); stopping=10*unrestricted LET for water density 1.'},indent=2)+'\n')
    print(target,flush=True)

if __name__=='__main__': main()
