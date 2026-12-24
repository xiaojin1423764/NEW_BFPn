#!/usr/bin/env python3
"""Run the complete Water230 joint case with only its primary removal table replaced."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from analyze_water230_joint_fluka_residual import FOLDERS, ROOT, read, sha
from run_water230_peak_elastic import check_ledgers

WORK = ROOT/'results/water230-primary-sigma101-20261216'
EVENT = ROOT/'original_equation_input_audit/pooled_g20_min11'
RATE = EVENT/'input/cross_total.txt'
ENV = 'BFPN_WATER230_PRIMARY_SIGMA101'
ARCHIVED_SOURCE = FOLDERS[1].parent/'source'
ANCHOR = '    std::vector<double> h_sigma_primary = h_sigma_loss;\n'
PATCH = r'''
    if (const char* path = std::getenv("BFPN_WATER230_PRIMARY_SIGMA101")) {
        if (phys.material_name != "water" || grid.Ng != 500 || grid.energy_min != 1.0 ||
            std::abs(grid.dg - .518) > 1.e-12 || std::abs(phys.density - 1.) > 1.e-12 ||
            !phys.primary_rangeout_removal_centers.empty()) {
            throw std::runtime_error("Primary sigma101 table requires the Water230 500-group setup");
        }
        std::ifstream table(path);
        for (double& rate : h_sigma_primary) {
            if (!(table >> rate) || !std::isfinite(rate) || rate < 0.) {
                throw std::runtime_error("Expected 500 nonnegative primary sigma101 rates in cm^-1");
            }
        }
        table >> std::ws;
        if (!table.eof()) {
            throw std::runtime_error("Extra data in primary sigma101 table");
        }
        std::cout << "Primary sigma101 override: " << path << std::endl;
    }
'''
AUDIT = r'''
    {
        std::ofstream audit("sigma101_coefficients.csv");
        if (!audit) throw std::runtime_error("Cannot write sigma101 coefficient audit");
        audit << "group,E_mid,primary_loss,secondary_loss,old_source\n" << std::setprecision(17);
        for (int g = 0; g < grid.Ng; ++g) {
            audit << g << ',' << grid.energy_min + (g + .5) * grid.dg << ','
                  << h_sigma_primary[g] << ',' << h_sigma_loss[g] << ',' << h_sigma_source[g] << '\n';
        }
    }
'''


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def base(n):
    folder = FOLDERS[(11, 21).index(n)]
    return folder, json.loads((folder/'run_manifest.json').read_text())


def build():
    WORK.mkdir(exist_ok=True)
    source = WORK/'source'
    _, manifest = base(21)
    for filename, checksum in manifest['source_sha256'].items():
        assert sha(ARCHIVED_SOURCE/'src'/filename) == checksum
    shutil.copytree(ARCHIVED_SOURCE, source)
    solver = source/'src/bfpm_solver.cu'
    text = solver.read_text()
    point = '    d_mu.copyFromHost(h_mu.data(), grid.Ng * 3);'
    for old, new in ((ANCHOR, ANCHOR+PATCH), (point, AUDIT+'\n'+point)):
        assert text.count(old) == 1
        text = text.replace(old, new)
    solver.write_text(text)
    with (WORK/'build.log').open('w') as log:
        for cmd in (['cmake','-S',str(ROOT),'-B',str(WORK/'build'),f'-DSOURCE={source}',
                     '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                     '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                    ['cmake','--build',str(WORK/'build'),'--target','bfp_full_metric_solver','-j','6']):
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)


def assert_coefficients(folder, manifest, replace):
    cmd = manifest['command']
    original = np.loadtxt(Path(cmd[cmd.index('--data')+1])/'cross_total.txt')
    secondary_source = np.loadtxt(Path(cmd[cmd.index('--secondary-data')+1])/'cross_total.txt')
    coeff = read(folder/'sigma101_coefficients.csv')
    np.testing.assert_array_equal(coeff['group'], np.arange(500))
    np.testing.assert_allclose(coeff['E_mid'], 1+(np.arange(500)+.5)*.518, rtol=0, atol=2e-12)
    np.testing.assert_array_equal(coeff['secondary_loss'], original)
    np.testing.assert_array_equal(coeff['old_source'], secondary_source)
    np.testing.assert_array_equal(coeff['primary_loss'], np.loadtxt(RATE) if replace else original)
    return coeff


def run(n, steps, replace):
    folder, manifest = base(n)
    for path, checksum in manifest['inputs_sha256'].items():
        assert sha(Path(path)) == checksum, path
    for path, field in (('BFPN_PRIMARY_ELASTIC_JUMP', 'elastic_table_sha256'),
                        ('BFPN_JOINT_BIRTH_SOURCE', 'joint_source_sha256')):
        assert sha(Path(manifest['environment'][path])) == manifest[field]
    rate_meta = json.loads((EVENT/'input_manifest.json').read_text())
    for path, checksum in rate_meta['raw_sha256'].items():
        assert sha(Path(path)) == checksum, path
    out = WORK/f'angle{n}'/('full' if steps == 2000 else ('override_smoke' if replace else 'off_regression'))
    out.mkdir(parents=True)
    cmd = manifest['command'].copy()
    cmd[0] = str(WORK/'build/bfp_full_metric_solver')
    cmd[cmd.index('--time')+1] = str(steps*.02)
    cmd[cmd.index('--output-dir')+1] = str(out)
    opts = manifest['environment'].copy()
    if replace:
        opts[ENV] = str(RATE)
    env = dict((k,v) for k,v in os.environ.items() if not k.startswith('BFPN_'))
    env.update(opts)
    write(out/'run_manifest.json', dict(command=cmd, environment=opts, steps=steps, angle=n,
        binary_sha256=sha(Path(cmd[0])), reference_manifest_sha256=sha(folder/'run_manifest.json'),
        event_rate_sha256=sha(RATE) if replace else None, event_rate_meta=rate_meta if replace else None,
        source_sha256={k:sha(WORK/'source/src'/k) for k in manifest['source_sha256']},
        frozen_inputs_sha256=manifest['inputs_sha256'], joint_source_sha256=manifest['joint_source_sha256'],
        scope='Override primary sigma101 only; frozen secondary loss and birth operator.'))
    write(out/'status.json', dict(complete=False, steps=steps))
    print(f'Starting {out} ({steps} steps)', flush=True)
    start = time.monotonic()
    with (out/'run.log').open('w') as log:
        subprocess.run(['stdbuf','-oL',*cmd], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.monotonic()-start
    coeff = assert_coefficients(out, manifest, replace)
    for name in ('stopping_faces_audit.csv', 'straggling_audit.csv', 'secondary_kernel_audit.csv'):
        np.testing.assert_array_equal(read(out/name), read(folder/name))
    check_ledgers(out, steps, True)
    d, s = [read(out/name) for name in ('dose_components_audit.csv','secondary_score_partition.csv')]
    ref = read(folder/'dose_components_audit.csv')[:steps]
    assert len(d) == len(s) == steps and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    np.testing.assert_array_equal(d['depth_cm'], ref['depth_cm'])
    if not replace:
        for name in ('dose_components_audit.csv', 'secondary_score_partition.csv', 'joint_birth_ledger.csv'):
            now, old = read(out/name), read(folder/name)
            for k in now.dtype.names:
                np.testing.assert_allclose(now[k], old[k][:len(now)], atol=2e-12, rtol=2e-12, err_msg=f'{name}: {k}')
    b, cn = [read(out/name) for name in ('joint_birth_ledger.csv','cn_energy_ledger.csv')]
    cn = cn[cn['secondary']==1]
    assert len(b) == len(cn) == 2*steps
    np.testing.assert_array_equal(b['dx_cm'], cn['dt'])
    np.testing.assert_allclose(b['gpu_E'], cn['source_energy'], rtol=8e-14, atol=1e-14)
    for unit in ('E','N'):
        expected = sum(b[f'{part}_{unit}'] for part in ('cutoff','backward','outside_chart','transported'))
        np.testing.assert_allclose(b[f'all_{unit}'],expected, atol=1e-14, rtol=1e-12)
        np.testing.assert_allclose(b[f'gpu_{unit}'],b[f'transported_{unit}'], atol=1e-14, rtol=1e-6)
    log = (out/'run.log').read_text()
    audits = [dict(field.split('=',1) for field in line.split() if '=' in field)
              for line in log.splitlines() if line.startswith('PCG_AUDIT ')]
    assert {a['id'] for a in audits} == {'0','1'} and len(audits) == 2
    for a in audits:
        assert a['grid'] == f'{n}x{n}' and float(a['max_true_rel']) < 1e-9
        assert all(int(a[k]) == 0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
    if steps == 2000:
        # Check the first comparison against the previous 6 cm test. It used a shared
        # rate input; its primary must match the new strictly primary-only override.
        if n == 11:
            short = ROOT/'results/water230-joint-grid-dose-20261216/sigma101_control_6cm'
            short_d = read(short/'dose_components_audit.csv')
            np.testing.assert_allclose(d['primary_continuous'][:300],short_d['primary_continuous'],atol=2e-12,rtol=2e-12)
            new_spectrum = read(out/'primary_crossing_spectrum.csv')
            old_spectrum = read(short/'primary_crossing_spectrum.csv')
            for key in ('number_current','energy_current'):
                np.testing.assert_allclose(new_spectrum[key][new_spectrum['depth_cm']==6.],old_spectrum[key],atol=2e-12,rtol=2e-12)
    outputs = ('sigma101_coefficients.csv','dose_components_audit.csv','secondary_score_partition.csv',
               'joint_birth_ledger.csv','ledger_summary.json')
    if steps == 2000:
        outputs += ('primary_crossing_spectrum.csv',)
    write(out/'status.json', dict(complete=True, steps=steps, seconds=elapsed, pcg_audits=audits,
        primary_changed_groups=int(np.count_nonzero(coeff['primary_loss']!=coeff['secondary_loss'])),
        verified_frozen_secondary_coefficients=True, hashes={k:sha(out/k) for k in outputs}))
    print(f'Completed and verified {out} in {elapsed:.1f} s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', action='store_true')
    p.add_argument('--angle', type=int, choices=(11,21), default=11)
    p.add_argument('--full', action='store_true')
    p.add_argument('--regression', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.build:
        build()
    if args.regression:
        run(args.angle, 12, False)
    if args.smoke:
        run(args.angle, 12, True)
    if args.full:
        run(args.angle, 2000, True)


if __name__ == '__main__':
    main()
