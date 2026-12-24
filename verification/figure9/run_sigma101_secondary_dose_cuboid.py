#!/usr/bin/env python3
"""Replay the cuboid runs to test sigma101 only in Eq. (10.9) scoring."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from run_sigma101_material_cases import ARCHIVE, DENSITY, ROOT, WORK, digest, material, write

OUT = ROOT/'results/sigma101-secondary-dose-cuboid-20261220'
CASES = ('bone230', 'water230', 'water100', 'bone100')
EXTRA = 'secondary_sigma101_dose.csv'
ANCHOR = '                const double sms = strict_idd(d_F1.data(), d_f_F1.data(), d_S_s.data(), d_sigma_c.data(), d_T_c.data(), true, false, d_full_secondary_source.data(), true);'
SCORE = r'''                // Experimental scorer: use the primary sigma101 input table only
                // for the secondary collision term in the dose functional.
                const double sr = strict_idd(d_F1.data(), d_f_F1.data(), d_S_s.data(),
                                             d_primary_sigma_c.data(), d_T_c.data(), true, false, nullptr, false);
                static std::ofstream alt("secondary_sigma101_dose.csv");
                if (!alt) throw std::runtime_error("Cannot write secondary sigma101 dose audit");
                if (audit_step == 0) alt << "depth_cm,primary_material,secondary_sigma101,total_sigma101\n";
                alt << std::setprecision(17) << (audit_step+1)*grid.dt << ','
                    << pm << ',' << sr << ',' << pm+sr << '\n';
'''


def build(archived, out):
    source = out/'source'
    if not source.exists():
        shutil.copytree(archived, source)
    target = source/'src/bfpm_solver.cu'
    text = (archived/'src/bfpm_solver.cu').read_text()
    if text.count(ANCHOR) != 1:
        raise ValueError(f'Unexpected archived scorer: {archived}')
    updated = text.replace(ANCHOR, SCORE+ANCHOR)
    if target.read_text() != updated:
        target.write_text(updated)
    folder = out/'build'
    subprocess.run(['cmake', '-S', str(ROOT), '-B', str(folder), f'-DSOURCE={source}',
                    '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc', '-DCMAKE_BUILD_TYPE=Release',
                    '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp -lineinfo'], check=True)
    subprocess.run(['cmake', '--build', str(folder), '--target', 'bfp_full_metric_solver', '-j', '2'], check=True)
    return folder/'bfp_full_metric_solver'


def read(path):
    values = np.genfromtxt(path, delimiter=',', names=True)
    assert np.isfinite(values.view(np.float64)).all(), path
    return values


def validate(folder, original, case, angle):
    # Preserve transport and old dose outputs; measure the new score separately.
    for name in ('sigma101_coefficients.csv', 'joint_birth_ledger.csv', 'dose_components_audit.csv',
                 'secondary_score_partition.csv', 'primary_crossing_spectrum.csv'):
        a, b = read(folder/name), read(original/name)
        assert a.shape == b.shape and a.dtype == b.dtype, name
        for key in a.dtype.names:
            np.testing.assert_allclose(a[key], b[key], rtol=1e-7, atol=2e-9, err_msg=f'{name}: {key}')
    old = read(folder/'dose_components_audit.csv')
    new = read(folder/EXTRA)
    x = old['depth_cm']
    np.testing.assert_allclose(x, .02*np.arange(1, 2001), rtol=0, atol=2e-11)
    np.testing.assert_array_equal(x, new['depth_cm'])
    np.testing.assert_array_equal(old['primary_material'], new['primary_material'])
    np.testing.assert_allclose(new['total_sigma101'], new['primary_material']+new['secondary_sigma101'], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(old['last_total'], old['primary_material']+old['secondary_material'], rtol=1e-14, atol=1e-14)
    rho = DENSITY[material(case)]
    refdir = ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous'
    stem = f'{material(case)}_{case[-3:]}'
    p, s = [np.loadtxt(refdir/f'{stem}_{label}.txt') for label in ('idd_primary_output', 'idd_secondary_difference')]
    np.testing.assert_array_equal(p[:,0], s[:,0])
    ref = (p[:,1]+s[:,1])*1000*rho
    f = np.interp(x, p[:,0], ref)
    before, after = rho*old['last_total'], rho*new['total_sigma101']
    delta = rho*(new['secondary_sigma101']-old['secondary_material'])
    np.testing.assert_allclose(after-before, delta, rtol=0, atol=1e-13)
    np.savetxt(folder/'total_comparison_MeV_per_cm.csv', np.column_stack((x, before, after, delta, f)),
               delimiter=',', header='depth_cm,gpu_108_109_old_secondary_rate,gpu_108_109_sigma101_secondary_rate,delta,fluka_all_particle_total', comments='')
    def metrics(y):
        d = y-f
        dn = 100*(np.maximum(y,0)/y.max()-f/ref.max())
        return dict(peak=float(y.max()), peak_cm=float(x[y.argmax()]), peak_bias_percent=float(100*(y.max()/ref.max()-1)),
                    integrated=float(.02*y.sum()), mae=float(np.mean(abs(d))), rmse=float(np.sqrt(np.mean(d*d))),
                    normalized_mae_pp=float(np.mean(abs(dn))), normalized_rmse_pp=float(np.sqrt(np.mean(dn*dn))))
    rows = [dict(case=case, angle=angle, secondary_dose_rate=label, fluka_peak=float(ref.max()), **metrics(y))
            for label, y in (('old_sigma_ct', before), ('sigma101', after))]
    return rows


def run_case(out, original, binary, case, angle):
    folder = out/case/f'angle{angle}'
    folder.mkdir(parents=True, exist_ok=True)
    done = folder/'status.json'
    if done.exists():
        state = json.loads(done.read_text())
        if state.get('complete') and state.get('new_score_sha256') == digest(folder/EXTRA):
            return state['metrics']
    old = json.loads((original/'run_manifest.json').read_text())
    status = json.loads((original/'status.json').read_text())
    assert status['complete'] and status['steps'] == 2000
    for name, checksum in status.get('output_sha256', status.get('hashes', {})).items():
        assert digest(original/name) == checksum, name
    for name, checksum in old.get('inputs', old.get('frozen_inputs_sha256', {})).items():
        assert digest(Path(name)) == checksum, name
    command = [str(binary), *old['command'][1:]]
    command[command.index('--output-dir')+1] = str(folder)
    env = old['environment']
    if archived_hash := old.get('binary_sha256'):
        assert digest(Path(old['command'][0])) == archived_hash
    if rate_hash := old.get('event_rate_sha256'):
        assert digest(Path(env['BFPN_WATER230_PRIMARY_SIGMA101'])) == rate_hash
        assert digest(Path(env['BFPN_JOINT_BIRTH_SOURCE'])) == old['joint_source_sha256']
    write(folder/'run_manifest.json', dict(command=command, environment=env, original_run=str(original),
          original_manifest_sha256=digest(original/'run_manifest.json'), binary_sha256=digest(binary),
          scope='Same solver, transport and source; Eq. (10.9) scoring only uses the primary sigma101 table.',
          fluka_reference='Archived cuboid all-particle DOSE'))
    start = time.monotonic()
    write(done, dict(complete=False))
    try:
        with (folder/'run.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}, **env},
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        rows = validate(folder, original, case, angle)
        write(done, dict(complete=True, elapsed_seconds=time.monotonic()-start, metrics=rows,
                        new_score_sha256=digest(folder/EXTRA)))
    except Exception as exc:
        write(done, dict(complete=False, error=repr(exc)))
        raise
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--angles', type=int, choices=(11, 21), nargs='+', default=[11],
                        help='Angular grid sizes to run (default: 11).')
    opts = parser.parse_args()
    out = opts.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status = out/'queue_status.json'
    built, completed, results = {}, [], []
    try:
        for n in dict.fromkeys(opts.angles):
            for case in CASES:
                archive = ARCHIVE if case == 'water230' else WORK
                name = f'{case}/angle{n}'
                if archive not in built:
                    write(status, dict(state='building', current=name, completed=completed))
                    built[archive] = build(archive/'source', out/'cuda'/archive.name)
                write(status, dict(state='gpu', current=name, completed=completed))
                print(f'GPU start {name}', flush=True)
                original = (archive if case == 'water230' else archive/case)/f'angle{n}'/'full'
                results.extend(run_case(out, original, built[archive], case, n))
                with (out/'metrics.tmp').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(results[0]))
                    writer.writeheader()
                    writer.writerows(results)
                (out/'metrics.tmp').replace(out/'metrics.csv')
                completed.append(name)
                print(f'GPU verified {name}: {results[-2:]}', flush=True)
        write(status, dict(state='complete', completed=completed))
    except Exception as exc:
        write(status, dict(state='failed', current=name, error=repr(exc), completed=completed))
        raise


if __name__ == '__main__':
    main()
