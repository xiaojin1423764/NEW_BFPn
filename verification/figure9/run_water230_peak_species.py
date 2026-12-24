#!/usr/bin/env python3
"""Replicate the Water230 same-run species deposition tallies with two new seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from run_water230_full_fine_t import ROOT, digest, write

EXISTING = ROOT / 'consistent_source_primary_audit/fluka_matched_dose'
EXTERNAL = ROOT.parents[2] / 'BFPn_GPU'
FLUKA = Path('/home/xiaojin/Downloads/fluka4-5.2')
N = 200_000
SPECIES = ('total', 'beam_primary', 'all_protons', 'other_protons', 'nonprotons')


def run_seed(work, seed):
    folder = work / f'seed_{seed}'
    folder.mkdir()
    original = (EXISTING/'matched.inp').read_text()
    inp, n = re.subn(r'(?m)^(RANDOMIZ\s+1\.0\s+)1230199$', rf'\g<1>{seed}', original)
    assert n == 1 and 'START       200000.0' in inp
    (folder/'matched.inp').write_text(inp)
    env = os.environ.copy()
    env['FLUPRO'] = str(FLUKA)
    env['PATH'] = str(FLUKA/'bin') + os.pathsep + env.get('PATH','')
    with (folder/'run.log').open('w') as log:
        subprocess.run([str(FLUKA/'bin/rfluka'),'-M','1','matched'],cwd=folder,env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    report = (folder/'matched001.out').read_text()
    assert 'Total CPU time used to follow all primary particles' in report
    print(f'FLUKA seed {seed}: transport finished',flush=True)
    spec = importlib.util.spec_from_file_location('fluka_parser',EXTERNAL/'scripts/process_fluka_paper_outputs.py')
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    scores = []
    depth = None
    with (folder/'processing.log').open('w') as log:
        for unit in (51,52,57):
            tag = f'sum{unit}'
            for args in (['usbsuw',tag,f'matched001_fort.{unit}'],['usbrea',tag+'.lis',tag+'.bnn']):
                subprocess.run([str(FLUKA/'bin/fluprocess.py'),*args],cwd=folder,env=env,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            x,dose,_ = parser.parse_usrbin_lis(folder/(tag+'.lis'))
            if depth is not None:
                np.testing.assert_array_equal(x,depth)
            depth=x
            scores.append(1000*dose)  # GeV/g times transverse area, water density 1 g/cm^3.
    total,primary,protons=scores
    arr=np.column_stack((total,primary,protons,protons-primary,total-protons))
    assert arr.shape == (4000,5) and np.isfinite(arr).all()
    np.testing.assert_allclose(arr[:,1]+arr[:,3]+arr[:,4],arr[:,0],rtol=0,atol=1e-13)
    np.savetxt(folder/'dose.csv',np.column_stack((depth,arr)),delimiter=',',comments='',header='depth_cm,'+','.join(SPECIES))
    write(folder/'status.json',dict(complete=True,seed=seed,histories=N,input_sha256=digest(folder/'matched.inp'),
                                    direct_tallies_sha256={u:digest(folder/f'matched001_fort.{u}') for u in (51,52,57)}))
    return depth,arr


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path)
    args=ap.parse_args()
    work=args.work.resolve(); work.mkdir(parents=True)
    old=np.genfromtxt(EXISTING/'matched_dose_MeV_per_cm.csv',delimiter=',',names=True)
    x=old['depth_cm']
    old_values=np.column_stack([old[key] for key in ('total','beam_primary','all_protons','secondary_protons','nonproton_remainder')])
    assert old_values.shape==(4000,5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs=list(pool.map(lambda seed:run_seed(work,seed),(2230199,3230199)))
    all_scores=[old_values]
    for depth,arr in runs:
        np.testing.assert_array_equal(depth,x)
        all_scores.append(arr)
    a=np.stack(all_scores)
    np.save(work/'seed_scores_MeV_per_cm.npy',a)
    y=a.mean(axis=0);se=a.std(axis=0,ddof=1)/np.sqrt(len(a))
    np.savetxt(work/'species.csv',np.column_stack((x,y,se)),delimiter=',',comments='',
               header='depth_cm,'+','.join((*SPECIES,*(f'{s}_SE' for s in SPECIES))))
    write(work/'summary.json',dict(complete=True,histories=N*len(a),seeds=[1230199,2230199,3230199],
                                   existing_dose_sha256=digest(EXISTING/'matched_dose_MeV_per_cm.csv'),
                                   limits='Use paired subtractions within each seed. BEAMPART is a scorer label; all-proton minus BEAMPART and total minus all-proton are deposition partitions, not transport source terms. SE is across three seed means.'))
    print(f'FLUKA species finished: {N*len(a)} histories',flush=True)


if __name__=='__main__':
    main()
