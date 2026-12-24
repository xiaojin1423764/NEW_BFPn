"""Run the first 6 cm of the 11x11 joint case with a FLUKA event-rate table."""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from analyze_water230_joint_fluka_residual import FOLDERS, OUT, ROOT, read, sha


def main():
    base = FOLDERS[0]
    result = OUT.parent/'sigma101_control_6cm'
    result.mkdir()
    work_data = result/'data'
    work_data.mkdir()
    manifest = json.loads((base/'run_manifest.json').read_text())
    cmd = manifest['command'].copy()
    assert sha(Path(cmd[0])) == manifest['binary_sha256']
    for path, checksum in manifest['inputs_sha256'].items():
        assert sha(Path(path)) == checksum, path
    original_data = Path(cmd[cmd.index('--data')+1])
    pooled = ROOT/'original_equation_input_audit/pooled_g20_min11/input/cross_total.txt'
    assert np.loadtxt(pooled).shape == (500,)
    for item in original_data.iterdir():
        (work_data/item.name).symlink_to(pooled if item.name == 'cross_total.txt' else item)
    for flag, value in [('--data', work_data), ('--time', '6.0'), ('--output-dir', result)]:
        cmd[cmd.index(flag)+1] = str(value)
    opts = manifest['environment']
    env = {key: value for key,value in os.environ.items() if not key.startswith('BFPN_')}
    env.update(opts)
    assert sha(Path(opts['BFPN_PRIMARY_ELASTIC_JUMP'])) == manifest['elastic_table_sha256']
    assert sha(Path(opts['BFPN_JOINT_BIRTH_SOURCE'])) == manifest['joint_source_sha256']
    result_meta = dict(command=cmd, environment=opts, event_table=str(pooled), event_table_sha256=sha(pooled),
                       binary_sha256=manifest['binary_sha256'], reference_manifest_sha256=sha(base/'run_manifest.json'),
                       scope='First 6 cm of the 11x11 coupled run. Replace cross_total.txt in --data. '
                       'Compare primary only; secondary loss may also use that file and is not evaluated.')
    (result/'run_manifest.json').write_text(json.dumps(result_meta,indent=2)+'\n')
    t = time.monotonic()
    with (result/'run.log').open('w') as stream:
        subprocess.run(['stdbuf','-oL',*cmd], env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    dose = read(result/'dose_components_audit.csv')
    ref_dose = read(base/'dose_components_audit.csv')
    assert len(dose) == 300 and np.isfinite(dose['primary_continuous']).all()
    np.testing.assert_array_equal(dose['depth_cm'],ref_dose['depth_cm'][:300])
    tables = [read(folder/'stopping_faces_audit.csv') for folder in (base,result)]
    np.testing.assert_array_equal(*tables)
    np.testing.assert_array_equal(read(base/'straggling_audit.csv'), read(result/'straggling_audit.csv'))
    old, new = [read(folder/'primary_crossing_spectrum.csv') for folder in (base,result)]
    assert len(new)==500 and np.all(new['depth_cm']==6)
    old, new = [float(s['number_current'][s['depth_cm']==6].sum()) for s in (old,new)]
    fluka = json.loads((OUT/'joint_fluka_primary_residual.json').read_text())['rows'][0]['FLUKA']['number']
    log = (result/'run.log').read_text().splitlines()
    audits = [dict(v.split('=',1) for v in line.split() if '=' in v) for line in log if line.startswith('PCG_AUDIT ')]
    assert len(audits) == 2
    for a in audits:
        assert float(a['max_true_rel']) < 1e-9
        assert all(int(a[k]) == 0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
    stats = dict(complete=True, seconds=time.monotonic()-t, depth_cm=6.,
                 primary_number_original=old, primary_number_replaced=new, primary_number_FLUKA=fluka,
                 fraction_original_excess_removed=(old-new)/(old-fluka),
                 primary_dose_original=float(ref_dose['primary_continuous'][299]),
                 primary_dose_replaced=float(dose['primary_continuous'][299]),
                 rate_log=next(line for line in log if line.startswith('Beam-energy sigma_c:')),
                 pcg_audits=audits)
    (result/'summary.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(json.dumps(stats,indent=2))


if __name__ == '__main__':
    main()
