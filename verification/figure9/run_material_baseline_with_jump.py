#!/usr/bin/env python3
"""Cuboid jump-only controls for Water100, Bone230 and Bone100."""
import argparse
from pathlib import Path
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from verify_cuboid_baseline import LOCK, ROOT, read_json, resolve, sha256, verify
from run_water230_baseline_with_jump import TABLE as WATER_TABLE, write_json

OUT = ROOT/'results/material-baseline-jump-20261228'
MAT = ROOT/'results/sigma101-material-cases-20261217'
WATER_AUDIT = ROOT/'primary_elastic_jump_audit'
EXTERNAL = ROOT.parents[2]/'BFPn_GPU'
FLUKA = ROOT.parents[4]/'Downloads/fluka4-5.2'
CASES = ('water100', 'bone230', 'bone100')
BONE_DENSITY = 1.757
BONE = OUT/'bone_input'
BONE_BIN = OUT/'build/bfp_full_metric_solver'
BONE_TABLE = BONE/'elastic_jump_64_density_normalized.txt'
SOURCE = OUT/'source'
KEY = 'BFPN_PRIMARY_ELASTIC_JUMP'


def read(path):
    return np.genfromtxt(path, delimiter=',', names=True)


def build():
    """Same build settings, with the jump compatibility check extended to bone."""
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(MAT/'source', SOURCE, dirs_exist_ok=True)
    solver = SOURCE/'src/bfpm_solver.cu'
    original = (MAT/'source/src/bfpm_solver.cu').read_text()
    old = 'phys.material_name!="water" || grid.Ng!=500 || grid.energy_min!=1.0 ||'
    new = '(phys.material_name!="water" && phys.material_name!="bone") || grid.Ng!=500 || grid.energy_min!=1.0 ||'
    assert original.count(old) == 1 and old in original[original.index('const bool jump_enabled'):original.index('const bool jump_enabled')+600]
    solver.write_text(original.replace(old, new, 1))
    with (OUT/'build.log').open('w') as log:
        for cmd in (['cmake', '-S', str(ROOT), '-B', str(OUT/'build'), f'-DSOURCE={SOURCE}',
                     '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc', '-DCMAKE_BUILD_TYPE=Release',
                     '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                    ['cmake', '--build', str(OUT/'build'), '--target', 'bfp_full_metric_solver', '-j', '6']):
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    write_json(OUT/'build_manifest.json', {'only_change': 'allow bone in the jump guard',
               'original_sha256': sha256(MAT/'source/src/bfpm_solver.cu'), 'modified_sha256': sha256(solver),
               'binary_sha256': sha256(BONE_BIN)})
    print('Bone-compatible CUDA solver built', flush=True)


def bone_table():
    import build_primary_elastic_jump as builder
    out = BONE/'fluka_continuation'
    out.mkdir(parents=True, exist_ok=True)
    scorer = WATER_AUDIT/'fluka_continuation/continuation.f'
    assert sha256(scorer) == read_json(scorer.with_name('status.json'))['scorer_sha256']
    shutil.copyfile(scorer, out/'continuation.f')
    base = (EXTERNAL/'fluka_inputs/paper_homogeneous/bone_230/paper_bone_230.inp').read_text()
    density_line, = [v for v in base.splitlines() if v.startswith('MATERIAL') and v.endswith('PBONE')]
    assert float(density_line[30:40]) == BONE_DENSITY
    start, end = base.index('* Dose in GeV/g'), base.index('RANDOMIZ')
    deck = base[:start]+'USERDUMP       100.0      49.0       0.0       1.0                    ELCONT\n'+base[end:]
    deck, n_seed = re.subn(r'(?m)^(RANDOMIZ +1\.0 +)\d+$', r'\g<1>3230287', deck)
    deck, n_hist = re.subn(r'(?m)^START .+$', 'START       200000.0', deck)
    assert n_seed == n_hist == 1
    (out/'continuation.inp').write_text(deck)
    env = dict(os.environ, FLUPRO=str(FLUKA))
    for name, cmd in (('compile', ['fff', 'continuation.f']), ('link', ['lfluka', '-o', 'continuation_solver', 'continuation.o']),
                      ('run', ['rfluka', '-e', str(out/'continuation_solver'), '-M', '1', 'continuation'])):
        with (out/f'{name}.log').open('w') as log:
            subprocess.run([str(FLUKA/'bin'/cmd[0]), *cmd[1:]], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert re.search(r'Total number of primaries run:\s*200000\b', (out/'continuation001.out').read_text())
    builder.OUT = BONE
    builder.main()
    raw = BONE/'kernel/elastic_jump_64.txt'
    lines = raw.read_text().splitlines()
    ng, _ = map(int, lines[0].split())
    offset = 1+ng+(ng+1)
    assert ng == 500
    # The shared CUDA operator multiplies all coefficients by the material density.
    # Store rates per mass so that multiplying by 1.757 restores the measured PBONE path rate.
    with BONE_TABLE.open('w') as f:
        f.write(lines[0]+'\n')
        for v in lines[1:1+ng]:
            f.write(f'{float(v)/BONE_DENSITY:.17g}\n')
        f.write('\n'.join(lines[1+ng:offset])+'\n')
        for row in lines[offset:]:
            g, *values = row.split()
            f.write(g+' '+' '.join(f'{float(v)/BONE_DENSITY:.17g}' for v in values)+'\n')
    bins = read(BONE/'kernel/elastic_event_bins.csv')
    valid = bins['events'] >= 100
    reachable = bins['Elo'] < 234.1
    assert valid[reachable].all(), 'Bone jump lacks coverage in a reachable energy bin'
    write_json(BONE/'jump_manifest.json', {'material': 'PBONE', 'density_g_cm3': BONE_DENSITY, 'calibration_MeV': 230,
               'histories': 200000, 'seed': 3230287, 'scorer_sha256': sha256(scorer),
               'deck_sha256': sha256(out/'continuation.inp'), 'raw_path_rate_table_sha256': sha256(raw),
               'gpu_mass_rate_table_sha256': sha256(BONE_TABLE), 'matched_elastic_events': int(bins['events'].sum()),
               'energyrange_MeV': [float(bins['Elo'][valid][0]), float(bins['Ehi'][valid][-1])],
               'density_scaling': 'Raw path rates and gains divided by PBONE density, restored by rho in CUDA.'})
    print(f'Bone jump table prepared from {int(bins["events"].sum())} matched events', flush=True)


def baseline(case):
    return ROOT/'results/water100-paper-T-20261227/angle11/gpu' if case == 'water100' else MAT/f'{case}/angle11/full'


def launch(case, mode='jump'):
    lock = read_json(LOCK)
    verify(lock, (case,), (11,), EXTERNAL)
    run = lock['cases'][case]['runs']['11']
    old = baseline(case)
    old_run = read_json(old/'run_manifest.json')
    out = OUT/case/('gpu' if mode == 'jump' else mode+'12')
    def expand(v):
        if v.startswith('@path:'):
            return str(resolve(v[6:], EXTERNAL))
        return str(out) if v == '@output' else v
    cmd = list(map(expand, run['command']))
    old_cmd = old_run['command'][:]
    old_cmd[old_cmd.index('--output-dir')+1] = str(out)
    cfg = {k: expand(v) for k, v in run['environment'].items()}
    assert cmd == old_cmd and cfg == old_run['environment'] and KEY not in cfg
    assert '--straggling-table' not in cmd and '--eq15-straggling' in cmd
    assert 'Step 2000, t = 40/40' in (old/'run.log').read_text()
    checksums = {k: sha256(Path(v)) for k, v in cfg.items()}
    if case.startswith('bone') and mode != 'baseline_smoke':
        assert sha256(BONE_BIN) == read_json(OUT/'build_manifest.json')['binary_sha256']
        cmd[0] = str(BONE_BIN)
    if mode == 'jump':
        if case == 'water100':
            assert sha256(WATER_TABLE) == read_json(WATER_TABLE.with_name('validation_64.json'))['table_sha256']
            cfg[KEY] = str(WATER_TABLE)
        else:
            assert sha256(BONE_TABLE) == read_json(BONE/'jump_manifest.json')['gpu_mass_rate_table_sha256']
            cfg[KEY] = str(BONE_TABLE)
    else:
        cmd[1] = '12'
        cmd[cmd.index('--time')+1] = '.24'
        cmd[cmd.index('--lx')+1] = '.24'
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'run_manifest.json', {'command': cmd, 'environment': cfg, 'baseline_manifest': str(old/'run_manifest.json'),
               'solver_sha256': sha256(Path(cmd[0])), 'input_sha256': checksums,
               'jump_table_sha256': sha256(Path(cfg[KEY])) if KEY in cfg else None, 'baseline_lock_sha256': sha256(LOCK)})
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(cfg)
    print(f'START {case} {mode}: {out}', flush=True)
    with (out/'run.log').open('x') as log:
        subprocess.run(['stdbuf', '-oL', *cmd], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    text = (out/'run.log').read_text()
    assert 'Solver completed.' in text
    if mode == 'jump':
        assert 'Step 2000, t = 40/40' in text
        report(case)


def check_bone_rebuild():
    for mode in ('baseline_smoke', 'rebuild_smoke'):
        launch('bone230', mode)
    top = OUT/'bone230'
    for f in ('dose_components_audit.csv', 'secondary_score_partition.csv', 'sigma101_coefficients.csv', 'straggling_audit.csv'):
        assert sha256(top/'baseline_smoke12'/f) == sha256(top/'rebuild_smoke12'/f), f
    for mode in ('baseline_smoke12', 'rebuild_smoke12'):
        assert len(read(top/mode/'dose_components_audit.csv')) == 12
    print('Bone solver with jump off reproduced locked solver in the 12-step check', flush=True)


def report(case):
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt

    lock = read_json(LOCK)
    old = baseline(case)
    new = OUT/case/'gpu'
    refpaths = [ROOT/p for p in lock['cases'][case]['reference_sha256']]
    raw = [read(p) for p in refpaths]
    x = (np.arange(2000)+.5)*.02
    for a in raw:
        np.testing.assert_allclose(a['depth_cm'].reshape(-1, 2).mean(1), x, rtol=0, atol=2e-11)
    fp, fs = (np.mean([a[k].reshape(-1, 2).mean(1) for a in raw], axis=0) for k in ('beam_primary','chart'))
    ps = []
    for path in (old, new):
        p, s = read(path/'dose_components_audit.csv'), read(path/'secondary_score_partition.csv')
        for a in (p, s):
            np.testing.assert_allclose(a['depth_cm']-.01, x, rtol=0, atol=2e-11)
        ps.append((p['primary_continuous'], s['secondary_continuous']))
    for name in ('sigma101_coefficients.csv', 'stopping_faces_audit.csv', 'straggling_audit.csv', 'secondary_kernel_audit.csv'):
        assert sha256(old/name) == sha256(new/name), name
    ledger = read(new/'primary_elastic_energy_ledger.csv')
    assert len(ledger) == 8000 and np.isfinite(ledger['current_after']).all()
    series = {'Primary': (fp, ps[0][0], ps[1][0]), 'Total': (fp+fs, sum(ps[0]), sum(ps[1]))}
    def norm(y): return 100*np.maximum(y, 0)/y.max()
    def err(d): return [float(np.mean(abs(d))), float(np.sqrt(np.mean(d*d)))]
    scores = {}
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27), layout='constrained')
    fig.suptitle(f'{case.capitalize()} cuboid | 11×11, 500 groups, paper T(E) | only primary elastic jump changed')
    for (kind, (ref, off, on)), (left, right) in zip(series.items(), axes):
        scores[kind] = {label: {'norm_mae_rmse_pp':err(norm(v)-norm(ref)), 'raw_mae_rmse':err(v-ref),
                        'peak_bias_percent':float(100*(v.max()/ref.max()-1)), 'peak_cm':float(x[v.argmax()]),
                        'peak':float(v.max()), 'fluka_peak_cm':float(x[ref.argmax()]), 'fluka_peak':float(ref.max())}
                        for label, v in (('off', off), ('on', on))}
        for ax, fn, unit in ((left, lambda y:y, 'MeV/cm per incident proton'), (right, norm, '% of own peak')):
            for v, style, label in zip((ref, off, on), ('k-', 'C1--', 'C0-'), ('FLUKA', 'Jump off', 'Jump on')):
                ax.plot(x, fn(v), style, label=label)
            ax.set(xlabel='Depth (cm)', ylabel=unit, xlim=(0, 40), title=kind)
            ax.legend()
            ax.grid(alpha=.25)
    out = OUT/case/'analysis'
    out.mkdir(exist_ok=True)
    with PdfPages(out/f'{case}_jump_on_off_idd.pdf') as pdf: pdf.savefig(fig)
    plt.close(fig)
    np.savetxt(out/f'{case}_jump_on_off_idd.csv', np.column_stack([x, *series['Primary'], *series['Total']]), delimiter=',',
               comments='', header='depth_cm,FLUKA_primary,GPU_primary_off,GPU_primary_on,FLUKA_total,GPU_total_off,GPU_total_on')
    write_json(out/f'{case}_jump_on_off_metrics.json', {'case':case, 'scores':scores, 'fluka_references':[str(p) for p in refpaths],
            'primary_energy_current_removed_by_jump_MeV_per_incident': float(np.sum(ledger['current_before']-ledger['current_after']))})
    print(f'DONE {case}: {scores}', flush=True)


def combined():
    inputs = [str(OUT/case/'analysis'/f'{case}_jump_on_off_idd.pdf') for case in CASES]
    subprocess.run(['pdfunite', *inputs, str(OUT/'water100_bone230_bone100_jump_on_off_idd.pdf')], check=True)
    write_json(OUT/'water100_bone230_bone100_jump_on_off_metrics.json',
               {c: read_json(OUT/c/'analysis'/f'{c}_jump_on_off_metrics.json') for c in CASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('bone-prepare','bone','water100','report','combine'))
    parser.add_argument('--case', choices=CASES)
    args = parser.parse_args()
    if args.stage == 'bone-prepare':
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(fn) for fn in (build, bone_table)]
            for t in tasks: t.result()
    elif args.stage == 'bone':
        check_bone_rebuild()
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(launch, case) for case in CASES[1:]]
            for t in tasks: t.result()
    elif args.stage == 'report':
        if not args.case: parser.error('--case is required for report')
        report(args.case)
    elif args.stage == 'combine': combined()
    else: launch('water100')
