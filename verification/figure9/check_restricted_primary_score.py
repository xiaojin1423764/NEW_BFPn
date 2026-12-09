"""Export restricted GETLET; rescore the unchanged primary state only.

FLUKA reference run prints a 0.3 MeV delta-ray production threshold.
This diagnostic does NOT replace transport stopping by restricted stopping.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from run_low_energy_stopping_audit import ROOT, digest, write
from analyze_water_dst import normalized
from diagnose_nonuniform_fluka_bias import stats

OUT = ROOT/'three_bias_sources_checked/restricted_score'
FLUKA = Path('/home/xiaojin/Downloads/fluka4-5.2')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = ROOT/'fluka_unrestricted_stopping/water'
    src = (base/'mgdraw_water_getlet.f').read_text()
    src = src.replace("PWATER_GETLET.csv", "PWATER_RESTRICTED_GETLET.csv")
    src = src.replace('unrestricted_LET', 'restricted_LET')
    src = src.replace('GETLET(1, EKIN, PLA, 0.0D0, 26)', 'GETLET(1, EKIN, PLA, 3.0D-4, 26)')
    (OUT/'restricted_getlet.f').write_text(src)
    shutil.copyfile(base/'paper_water_230_stopping.inp', OUT/'restricted.inp')
    env = os.environ.copy(); env['FLUPRO'] = str(FLUKA)
    for name, cmd in (
        ('compile', [str(FLUKA/'bin/fff'), 'restricted_getlet.f']),
        ('link', [str(FLUKA/'bin/lfluka'), '-o', str(OUT/'fluka_restricted'), 'restricted_getlet.o']),
        ('run', [str(FLUKA/'bin/rfluka'), '-e', str(OUT/'fluka_restricted'), '-M', '1', 'restricted'])):
        with (OUT/f'{name}.log').open('w') as log:
            subprocess.run(cmd, cwd=OUT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    table = np.loadtxt(OUT/'restricted001_PWATER_RESTRICTED_GETLET.csv', delimiter=',', skiprows=1)
    unrestricted = np.loadtxt(base/'paper_water_230_stopping001_PWATER_GETLET.csv', delimiter=',', skiprows=1)
    np.testing.assert_array_equal(table[:, 0], unrestricted[:, 0])
    assert (table[:, 1] <= unrestricted[:, 1]+1e-10).all()
    folder = ROOT/'water230_nonuniform_primary_verified/n41_alpha3'
    d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    faces = np.genfromtxt(folder/'stopping_faces_audit.csv', delimiter=',', names=True)
    S = np.interp(faces['energy_MeV'], table[:, 0], table[:, 1])
    h = np.diff(faces['energy_MeV'])
    weights = np.column_stack((h*(S[:-1]+S[1:])/2, h*(S[1:]-S[:-1])/6))
    moments = np.memmap(folder/'primary_moments.bin', dtype='float64', mode='r', shape=(2000, 500, 8))
    score = np.einsum('ngk,gk->n', moments[:, :, 2:4], weights)+S[0]*(moments[:, 0, 2]-moments[:, 0, 3])
    # Keep the same tiny T score residual, not its transport evolution.
    score += d['primary_continuous']-d['primary_stopping']
    x = d['depth_cm']
    ref = np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt')
    rows = []
    for name, raw in (('unrestricted', d['primary_continuous']), ('restricted_score_same_state', score)):
        e = 100*(normalized(raw)-np.interp(x, ref[:, 0], normalized(ref[:, 1])))
        rows.append({'score': name, **stats(x, raw), 'full_mae_pp': float(abs(e).mean()),
                     'full_rmse_pp': float(np.sqrt(np.mean(e**2))),
                     'plateau_rmse_pp': float(np.sqrt(np.mean(e[(x>0)&(x<6)]**2)))})
    np.savetxt(OUT/'same_state_scores.csv', np.column_stack((x, d['primary_continuous'], score)),
               delimiter=',', header='depth_cm,unrestricted,restricted_score_same_state', comments='')
    write(OUT/'summary.json', {'complete': True, 'threshold_MeV': .3, 'metrics': rows,
          'stopping_at_230_MeV': {name: float(np.interp(230, a[:, 0], a[:, 1])) for name, a in [('restricted', table), ('unrestricted', unrestricted)]},
          'table_sha256': digest(OUT/'restricted001_PWATER_RESTRICTED_GETLET.csv'),
          'scope': 'Score-only approximation on unchanged no-transverse primary state. Explicit electron transport and non-Gaussian hard energy-loss distribution are absent; this does not establish exact BEAMPART equivalence.'})
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()
