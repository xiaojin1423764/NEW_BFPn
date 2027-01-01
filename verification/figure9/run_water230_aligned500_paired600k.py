#!/usr/bin/env python3
"""Repeat the completed 300k Water230 run changing only the sigma101 table."""
from pathlib import Path

import numpy as np

from run_aligned500_cuboid_queue import (
    OUT as OLD_OUT, ROOT, SIGMA_KEY, check_gate, read_json, run_case, sha256,
    table, write_json,
)

CAL = ROOT/'results/sigma101-water-aligned500-paired600k-20261230'
OUT = CAL/'cuboid_angle11'
CASE = 'water230'


def main():
    previous = read_json(OLD_OUT/CASE/'complete.json')
    manifest = previous['manifest']
    assert manifest['case'] == CASE and manifest['primary_elastic_jump'] is False
    for path, digest in manifest['input_sha256'].items():
        assert sha256(Path(path)) == digest, path

    old_sigma = Path(manifest['environment'][SIGMA_KEY])
    sigma = CAL/'water'/old_sigma.name
    calibration_file = sigma.parent/'manifest.json'
    old, new = (read_json(p/'manifest.json') for p in (old_sigma.parent, sigma.parent))
    for field in ('material','density_g_cm3','energy_groups','energy_edges_MeV','calibration_beams_MeV'):
        assert old[field] == new[field], field
    assert (old['histories_per_run'],new['histories_per_run']) == (300_000,600_000)
    assert old['runs'].keys() == new['runs'].keys()
    assert new['energy_groups'] == 500 and new['energy_edges_MeV'] == [1.,260.]
    assert sha256(sigma) == new['table_sha256']
    values = np.loadtxt(sigma)
    assert values.shape == (500,) and np.all(np.isfinite(values) & (values>=0) & (values<1))

    command = manifest['command'].copy()
    command[command.index('--output-dir')+1] = str(OUT/CASE/'gpu')
    run = {**manifest, 'command':command, 'environment':{**manifest['environment'], SIGMA_KEY:str(sigma)},
           'sigma101_histories_per_run':new['histories_per_run'], 'control_300k':str(OLD_OUT/CASE),
           'input_sha256':{**manifest['input_sha256'], str(sigma):sha256(sigma),
                           str(calibration_file):sha256(calibration_file)}}

    gate = check_gate()
    metrics = run_case(run, gate, output_root=OUT)
    a, b = (table(p/CASE/'analysis'/'idd.csv') for p in (OLD_OUT, OUT))
    for key in ('depth_cm','FLUKA_primary','FLUKA_total'):
        np.testing.assert_array_equal(a[key],b[key])
    write_json(OUT/CASE/'analysis'/'comparison_300k_600k.json',
               {'300k':previous['metrics'], '600k':metrics})


if __name__ == '__main__':
    main()
