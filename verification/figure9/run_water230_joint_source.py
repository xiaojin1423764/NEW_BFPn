#!/usr/bin/env python3
"""Run the isolated Water230 primary-101 joint birth source experiment."""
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
HEADER = ROOT/'joint_birth_source.cuh'


def build(work, template):
    source = work/'source'
    assert digest(BASE/'source/src/bfpm_solver.cu') == template['solver_source_sha256']
    assert digest(BASE/'source/src/primary_elastic_jump.cuh') == template['jump_header_sha256']
    shutil.copytree(BASE/'source', source)
    shutil.copyfile(HEADER, source/'src/joint_birth_source.cuh')
    solver = source/'src/bfpm_solver.cu'
    text = solver.read_text()
    anchor = '#include "primary_elastic_jump.cuh"'
    assert text.count(anchor) == 1
    text = text.replace(anchor, anchor+'\n#include "joint_birth_source.cuh"')
    anchor = '    auto secondary_energy = [&] {\n'
    assert text.count(anchor) == 1
    text = text.replace(anchor, '''    const auto* joint_path=std::getenv("BFPN_JOINT_BIRTH_SOURCE");
    if (joint_path && (!centered_q1_source || !phys.projected_source_weak_form ||
        phys.legacy_secondary_source_dg || phys.material_name!="water" || grid.Ng!=500 ||
        (grid.Nmu!=11 && grid.Nmu!=21) || grid.Nmu!=grid.Nom || grid.energy_min!=1.0 ||
        std::abs(grid.dg-.518)>1.e-12 || std::abs(grid.du-2./(grid.Nmu+1))>1.e-12 ||
        std::abs(grid.dv-2./(grid.Nom+1))>1.e-12 || std::abs(phys.density-1.)>1.e-12)) {
        throw std::runtime_error("Unsupported grid or energy rule for the Water230 joint birth source");
    }
'''+anchor)
    anchor = ('                if (phys.projected_source_weak_form) {\n'
              '                    const auto source_start=Clock::now();')
    assert text.count(anchor) == 1
    text = text.replace(anchor, '''                if (joint_path) {
                    const auto source_start=Clock::now();
                    static joint_birth::Operator birth(joint_path,grid.Ng,grid.Nmu,grid.Ny,grid.Nz,stream_secondary);
                    birth.apply(d_F.data(),d_primary_stage_F.data(),d_full_secondary_source.data(),
                        half_dt,grid.energy_min,grid.dg,grid.du*grid.dv*grid.dy*grid.dz,stream_secondary);
                    if (profile) profile->energy_timing.secondary_source_seconds+=secondsSince(source_start);
                } else '''+anchor.lstrip())
    solver.write_text(text)
    with (work/'build.log').open('w') as log:
        for cmd in (['cmake','-S',str(ROOT),'-B',str(work/'build'),f'-DSOURCE={source}',
                     '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                     '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                    ['cmake','--build',str(work/'build'),'--target','bfp_full_metric_solver','-j','6']):
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)


def run(work, template, nx, name, angle):
    table = work/'input/joint_source.bin'
    table_meta = json.loads((table.parent/'joint_source_manifest.json').read_text())
    assert table_meta.get('angular_grid',[11,11]) == [angle,angle]
    table_hash = table_meta['file_sha256']
    assert digest(table) == table_hash
    assert digest(work/'source/src'/HEADER.name) == digest(HEADER)
    for path, sha in template['inputs_sha256'].items():
        assert digest(path) == sha, path
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    run_env = dict(template['environment'], BFPN_JOINT_BIRTH_SOURCE=str(table))
    env.update(run_env)
    assert digest(env['BFPN_PRIMARY_ELASTIC_JUMP']) == template['elastic_table_sha256']
    folder = work/name
    folder.mkdir()
    cmd = template['command'].copy()
    cmd[0] = str(work/'build/bfp_full_metric_solver')
    for flag in ('--nmu','--nom'):
        cmd[cmd.index(flag)+1] = str(angle)
    cmd[cmd.index('--time')+1] = str(nx*.02)
    cmd[cmd.index('--output-dir')+1] = str(folder)
    write(folder/'run_manifest.json', dict(command=cmd, steps=nx, angle=angle, environment=run_env,
        elastic_table_sha256=template['elastic_table_sha256'], binary_sha256=digest(cmd[0]),
        source_sha256={n:digest(work/'source/src'/n) for n in ('bfpm_solver.cu','primary_elastic_jump.cuh',HEADER.name)},
        inputs_sha256=template['inputs_sha256'], joint_source_sha256=table_hash,
        scope='Replace the full primary-to-secondary birth rate and joint energy/angle source, using primary FLUKA 101 events. Change no transport rate, coefficient or scoring.'))
    start = time.monotonic()
    print(f'Starting {name} ({nx} steps)',flush=True)
    with (folder/'run.log').open('w') as f:
        subprocess.run(['stdbuf','-oL',*cmd],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    elapsed = time.monotonic()-start
    base,_ = checked_input()
    check_ledgers(folder,nx,True)
    load = lambda path: np.genfromtxt(path,delimiter=',',names=True)
    if angle==11:
        dose, ref = load(folder/'dose_components_audit.csv'), load(BASE/'elastic_on/dose_components_audit.csv')[:nx]
        for col in ('depth_cm','primary_material','primary_continuous','primary_stopping','last_primary'):
            np.testing.assert_array_equal(dose[col],ref[col])
        if nx==2000:
            assert digest(folder/'primary_crossing_spectrum.csv')==digest(BASE/'elastic_on/primary_crossing_spectrum.csv')
    birth, cn = load(folder/'joint_birth_ledger.csv'), load(folder/'cn_energy_ledger.csv')
    cn = cn[cn['secondary']==1]
    assert len(birth)==len(cn)==2*nx
    np.testing.assert_array_equal(birth['call'],np.arange(2*nx))
    np.testing.assert_array_equal(birth['dx_cm'],cn['dt'])
    np.testing.assert_allclose(birth['gpu_E'],cn['source_energy'],rtol=8e-14,atol=1e-14)
    for suffix in ('N','E'):
        expected = sum(birth[f'{part}_{suffix}'] for part in ('cutoff','backward','outside_chart','transported'))
        np.testing.assert_allclose(birth[f'all_{suffix}'],expected,rtol=1e-12,atol=1e-14)
        np.testing.assert_allclose(birth[f'gpu_{suffix}'],birth[f'transported_{suffix}'],rtol=1e-6,atol=1e-14)
    verify(folder,'new',nx,base,elapsed)
    write(folder/'joint_birth_summary.json', dict(elapsed_seconds=elapsed,
        integrated={k:float(np.dot(birth[k],birth['dx_cm'])) for k in birth.dtype.names[2:]},
        max_abs_discrepancy={s:float(np.abs(birth[f'gpu_{s}']-birth[f'transported_{s}']).max()) for s in ('N','E')},
        max_abs_cn_source_energy_discrepancy=float(np.abs(birth['gpu_E']-cn['source_energy']).max()),
        primary_exact_against_11_control=True if angle==11 else None, scoring='Excluded kinetic energy is not scored as local deposition'))
    print(f'Completed and verified {name} in {elapsed:.2f} s',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--angle',type=int,choices=(11,21),default=11)
    parser.add_argument('--build',action='store_true')
    parser.add_argument('--steps',type=int,choices=(12,2000),required=True)
    args=parser.parse_args()
    work=args.work.resolve()
    template=json.loads((BASE/'elastic_on/run_manifest.json').read_text())
    if args.build:
        build(work,template)
    run(work,template,args.steps,'smoke' if args.steps==12 else 'full',args.angle)


if __name__=='__main__':
    main()
