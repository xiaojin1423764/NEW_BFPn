#!/usr/bin/env python3
"""Replay Water230 with an external, cell-constant secondary energy spectrum."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from run_water230_full_fine_t import ROOT, checked_input, digest, verify, write
from run_water230_peak_elastic import check_ledgers

BASE = ROOT/'results/water230-two-controls-20261215/elastic'


def allow_weak_external(source):
    main = source/'src/main.cu'
    text = main.read_text()
    gate = '    if (projected_source_weak_form && !secondary_source_q1_kernel_path.empty()) {\n'
    assert text.count(gate) == 1
    start = text.index(gate)
    end = text.index('    }\n',start)+len('    }\n')
    main.write_text(text[:start]+text[end:])


def build(work):
    source = work/'source'
    manifest = json.loads((BASE/'elastic_on/run_manifest.json').read_text())
    assert digest(BASE/'source/src/bfpm_solver.cu') == manifest['solver_source_sha256']
    assert digest(BASE/'source/src/primary_elastic_jump.cuh') == manifest['jump_header_sha256']
    shutil.copytree(BASE/'source', source)
    allow_weak_external(source)
    solver = source/'src/bfpm_solver.cu'
    text = solver.read_text()
    anchor = '    d_ker_e1.copyFromHost(h_ker_e1.data(), grid.Ng * grid.Ng);'
    assert text.count(anchor) == 1
    solver.write_text(text.replace(anchor, '''    if (phys.projected_source_weak_form && !phys.secondary_source_q1_kernel_path.empty()) {
        // The tabulated conditional spectrum is constant inside each incoming cell.
        // Its projection onto the odd input basis function is exactly zero.
        std::fill(h_ker_e2.begin(), h_ker_e2.end(), 0.0);
        std::ofstream out("lineage_energy_kernel_audit.csv");
        out << "input_group,mean_mass,slope_mass,mean_output_MeV\\n";
        for (int in = 0; in < grid.Ng; ++in) {
            double mass = 0.0, moment = 0.0;
            for (int dst = 0; dst <= in; ++dst) {
                const double c = h_ker_e1[static_cast<size_t>(dst)*grid.Ng+in];
                mass += c;
                moment += (grid.energy_min+(dst+.5)*grid.dg)*c;
            }
            energy_probability_sum[in] = h_sigma[in]>0 ? mass/h_sigma[in] : 0.0;
            energy_mean_output[in] = mass>0 ? moment/mass : 0.0;
            energy_active[in] = mass>0;
            out << std::setprecision(17) << in << ',' << mass << ",0," << energy_mean_output[in] << '\\n';
        }
    }
''' + anchor))
    with (work/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(work/'build'),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(work/'build'),'--target','bfp_full_metric_solver','-j','6'],
            stdout=log,stderr=subprocess.STDOUT,check=True)


def run(work, table, nx, name, fixed_rate):
    folder = work/name
    folder.mkdir()
    template = json.loads((BASE/'elastic_on/run_manifest.json').read_text())
    for path, sha in template['inputs_sha256'].items():
        assert digest(path) == sha, path
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(template['environment'])
    assert digest(env['BFPN_PRIMARY_ELASTIC_JUMP']) == template['elastic_table_sha256']
    cmd = template['command'].copy()
    cmd[0] = str(work/'build/bfp_full_metric_solver')
    cmd[cmd.index('--time')+1] = str(nx*.02)
    cmd[cmd.index('--output-dir')+1] = str(folder)
    cmd.extend(['--secondary-source-q1-kernel',str(table)])
    write(folder/'run_manifest.json',dict(command=cmd, steps=nx,
        environment=template['environment'], elastic_table_sha256=template['elastic_table_sha256'],
        binary_sha256=digest(cmd[0]), source_sha256={name:digest(work/'source/src'/name) for name in ('bfpm_solver.cu','main.cu','primary_elastic_jump.cuh')},
        spectrum_sha256=digest(table), inputs_sha256=template['inputs_sha256'],
        fixed_rate=fixed_rate, scope='Replace only P1 and optionally source production rate; P2, primary and secondary transport coefficients unchanged.'))
    start = time.monotonic()
    print(f'Starting {name} ({nx} depth steps)', flush=True)
    with (folder/'run.log').open('w') as log:
        subprocess.run(['stdbuf','-oL',*cmd],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    load = lambda path: np.genfromtxt(path,delimiter=',',names=True)
    dose = load(folder/'dose_components_audit.csv')
    ref = load(BASE/'elastic_on/dose_components_audit.csv')[:nx]
    for col in ['depth_cm','primary_material','primary_continuous','primary_stopping','last_primary']:
        np.testing.assert_array_equal(dose[col], ref[col])
    if nx == 2000:
        assert digest(folder/'primary_crossing_spectrum.csv') == digest(BASE/'elastic_on/primary_crossing_spectrum.csv')
    kernel = load(folder/'lineage_energy_kernel_audit.csv')
    old = load(BASE/'elastic_on/weak_source_energy_audit.csv')
    expected = np.loadtxt(table).reshape(-1,3)
    col = expected[:,0].astype(int)
    mass = np.bincount(col, weights=expected[:,2], minlength=500)
    moment = np.bincount(col, weights=expected[:,2]*(1+(expected[:,1]+.5)*.518), minlength=500)
    np.testing.assert_allclose(kernel['mean_mass'],mass,atol=2e-17,rtol=2e-13)
    np.testing.assert_allclose(kernel['mean_output_MeV'],np.divide(moment,mass,out=np.zeros(500),where=mass>0),atol=1e-12,rtol=2e-13)
    if fixed_rate:
        np.testing.assert_allclose(kernel['mean_mass'],old['mean_mass'],atol=2e-17,rtol=2e-13)
    check_ledgers(folder,nx,True)
    base,_ = checked_input()
    verify(folder,'new',nx,base,time.monotonic()-start)
    print(f'Completed and verified {name} in {time.monotonic()-start:.1f} s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--build',action='store_true')
    p.add_argument('--table',type=Path)
    p.add_argument('--name',default='fixed_rate')
    p.add_argument('--nx',type=int,choices=(12,2000),default=2000)
    p.add_argument('--measured-rate',action='store_true')
    a = p.parse_args()
    if a.build:
        build(a.work.resolve())
    if a.table:
        run(a.work.resolve(),a.table.resolve(),a.nx,a.name,not a.measured_rate)


if __name__ == '__main__':
    main()
