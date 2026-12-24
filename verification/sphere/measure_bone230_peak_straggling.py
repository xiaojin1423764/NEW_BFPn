#!/usr/bin/env python3
"""Measure PBONE electronic straggling independently of the sphere dose profile."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FIG9 = HERE.parent/'figure9'
sys.path.insert(0, str(FIG9))
from analyze_eq2_thin_foil import batch_sums, load_run
from run_local_coefficient_audit import FLUKA, OUT as EXACT, SCORER, digest, input_text
from run_water230_fine_t import estimate
from verify_straggling_theory import original_t

OUT = HERE/'results/bone230-radial-peak-shape/pbone-straggling'
STOP = FIG9/'fluka_unrestricted_stopping/paper_bone_230_primary_stopping001_PBONE_GETLET.csv'
NODES = (1, 2, 3, 5, 10, 15, 25, 40, 60, 80, 100, 130, 160, 195, 230, 260)
DENSITY = 1.757


def run(out, task):
    e, t, n, seed = task
    folder = out/f'e{e:g}_t{t:g}_s{seed}'
    folder.mkdir()
    archive = EXACT/'bone'
    binary = archive/'fluka_local'
    if (archive/'local.f').read_text() != SCORER:
        raise ValueError('Unexpected thin foil scoring routine')
    run_info = dict(energy_MeV=e, thickness_cm=t, histories=n, seed=seed, material='bone')
    (folder/'local.inp').write_text(input_text(e,t,n,seed,'bone'))
    with (folder/'run.log').open('w') as log:
        subprocess.run([str(FLUKA/'bin/rfluka'), '-e', str(binary), '-M', '1', 'local'],
                       cwd=folder, env=dict(os.environ, FLUPRO=str(FLUKA)), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    raw = folder/'local001_LOCAL.csv'
    status = dict(csv_sha256=digest(raw), complete=True)
    a = load_run(folder, run_info, status)
    _, blocks, _ = next(batch_sums(a, t))
    if blocks[:,0].sum() < .99*n:
        raise ValueError(f'Excessively many rejected histories: {folder}')
    (folder/'manifest.json').write_text(json.dumps({**run_info, **status},indent=2)+'\n')
    return e,t,blocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--histories', type=int, default=100000)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    stop = np.genfromtxt(STOP, delimiter=',', names=True)
    tasks = []
    for i,e in enumerate(NODES):
        s = np.interp(e,stop['energy_MeV'],stop['stopping_MeV_per_cm'])
        for j,ratio in enumerate((.4,1.)):
            t = float(f'{ratio*min(.025,.015*e/s):.6g}')
            tasks.append((e,t,args.histories,7410217+2039*i+307*j))
    print(f'{len(tasks)} PBONE foils, {sum(t[2] for t in tasks)} histories',flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i,(e,t,b) in enumerate(pool.map(lambda case: run(out,case), tasks),1):
            rows.append(dict(energy_MeV=e,thickness_cm=t,**estimate(b,t)))
            print(f'completed {i}/{len(tasks)}: {e:g} MeV, {t:g} cm',flush=True)
    with (out/'layers.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    coefficients = []
    for a,b in zip(rows[::2], rows[1::2]):
        e=a['energy_MeV']
        d0,d1 = a['mean_path_cm'],b['mean_path_cm']
        w0,w1 = d1/(d1-d0), -d0/(d1-d0)
        T = w0*a['T']+w1*b['T']
        se = np.hypot(w0*a['T_se'],w1*b['T_se'])
        prior = original_t(e,'bone')
        if T <= 0 or not np.isfinite(T):
            raise ValueError(f'Invalid zero-path T at {e:g} MeV')
        coefficients.append((e,T/DENSITY,se/DENSITY,prior/DENSITY))
    c = np.asarray(coefficients)
    np.savetxt(out/'zero_path_T_nodes.csv',c,delimiter=',',comments='',
               header='energy_MeV,T_MeV2_cm2_per_g,SE_MeV2_cm2_per_g,paper_T_MeV2_cm2_per_g')
    np.savetxt(out/'zero_path_T.csv',c[:,:2],delimiter=',',comments='',
               header='energy_MeV,T_MeV2_cm2_per_g')
    print(c,flush=True)


if __name__ == '__main__':
    main()
