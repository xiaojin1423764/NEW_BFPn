#!/usr/bin/env python3
"""Fresh FLUKA primary-101 calibration for water and bone on the GPU energy grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import os
import re
import subprocess

import numpy as np

import run_sigma101_material_cases as material
from run_water230_source_lineage import TEMPLATE, digest
from run_water_energy_sweep import momentum_fwhm_for_one_mev

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results/sigma101-water-bone-aligned500-20261230'
WATER_600K = OUT.with_name('sigma101-water-aligned500-paired600k-20261230')
WATER_230_600K = OUT.with_name('sigma101-water-1-230-paired600k-20261230')
BEAMS = (24, 75, 140, 200, 268)
MATERIAL_CASE = {'water': 'water230', 'bone': 'bone230'}
EDGES = np.linspace(1., 260., 501)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
NORMAL_HISTORIES = 300_000


def inputs(name, beam, seed, histories, *, energy_max=260.):
    deck = material.deck(MATERIAL_CASE[name], beam, seed, histories)
    row, = (line for line in deck.splitlines() if line.startswith('BEAM '))
    width = -momentum_fwhm_for_one_mev(beam)
    deck = deck.replace(row, f'{row[:10]}{-beam/1000:10.4f}{width:10.7f}{row[30:]}', 1)
    deck = deck.replace('RPP target -4 4 -4 4 0.0 40', 'RPP target -20 20 -20 20 0.0 90')
    assert deck.count('RPP target -20 20 -20 20 0.0 90') == 1
    assert re.search(r'(?m)^USERDUMP +100\.0', deck)
    deck = '\n'.join(line for line in deck.splitlines()
                     if not line.startswith(('USRBIN ', 'AUXSCORE ', 'USERWEIG '))) + '\n'
    hook, changed = re.subn(r'NHIST=200000', f'NHIST={histories}', TEMPLATE.read_text())
    assert changed == 1 and 'NBIN=500,' in hook and 'EMIN=1.0D0, EMAX=260.0D0' in hook
    hook = hook.replace('EMAX=260.0D0', f'EMAX={energy_max:.1f}D0')
    return deck, hook


def score(path, centers=CENTERS):
    a = np.genfromtxt(path, delimiter=',', names=True)
    np.testing.assert_allclose(a['energy_mid_mev'], centers, rtol=0, atol=1e-10)
    ell = a['track_length_cm']
    n = a['inelastic_101_count']
    nw = a['inelastic_101_weighted']
    assert np.isfinite(ell).all() and np.all(ell >= 0) and np.all(n >= 0)
    assert np.all(ell[n > 0] > 0), path
    np.testing.assert_array_equal(n, nw)
    return ell, n, nw


def run(root, name, beam, seed, histories, *, energy_max=260.):
    dest = root / 'fluka' / name / str(beam) / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    deck, hook = inputs(name, beam, seed, histories, energy_max=energy_max)
    if root == WATER_230_600K:
        previous = WATER_600K / dest.relative_to(root)
        assert deck == (previous/'lineage.inp').read_text(), previous
        assert hook == (previous/'lineage.f').read_text().replace('EMAX=260.0D0','EMAX=230.0D0'), previous
    state = dest / 'manifest.json'
    tally = dest / 'lineage001_PRIMARY_REMOVAL.csv'
    for p, data in [(dest/'lineage.inp', deck), (dest/'lineage.f', hook)]:
        if p.exists() and p.read_text() != data:
            raise RuntimeError(f'Existing run input changed: {p}')
        p.write_text(data)
    fluka = material.FLUKA
    if not state.exists():
        if any(dest.glob('fluka_*')):
            raise RuntimeError(f'Unfinished FLUKA run: {dest}')
        print(f'START {name} {beam} MeV seed {seed}: {histories:,} histories', flush=True)
        env = dict(os.environ, FLUPRO=str(fluka), PATH=str(fluka/'bin') + os.pathsep + os.environ['PATH'])
        for stage, cmd in [('compile', ['fff', 'lineage.f']),
                           ('link', ['lfluka', '-o', 'lineage_solver', 'lineage.o']),
                           ('run', ['rfluka', '-e', str(dest/'lineage_solver'), '-M', '1', 'lineage'])]:
            with (dest/f'{stage}.log').open('w') as log:
                subprocess.run([str(fluka/'bin'/cmd[0]), *cmd[1:]], cwd=dest, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        actual = re.search(r'Total number of primaries run:\s*(\d+)', (dest/'lineage001.out').read_text())
        assert actual and int(actual[1]) == histories, dest
        width = (energy_max-1.)/500
        ell, n, _ = score(tally, 1.+(np.arange(500)+.5)*width)
        material.write(state, dict(material=name, beam_MeV=beam, seed=seed, histories=histories,
            fluka_version=(fluka/'Version.tag').read_text().strip(), deck_sha256=digest(dest/'lineage.inp'),
            hook_sha256=digest(dest/'lineage.f'), scores_sha256=digest(tally),
            total_sampled_path_cm=float(ell.sum()), total_101=int(n.sum())))
        print(f'DONE {name} {beam} MeV seed {seed}: {int(n.sum()):,} ICODE 101 events', flush=True)
    else:
        m = json.loads(state.read_text())
        assert m['scores_sha256'] == digest(tally) and m['histories'] == histories, state
        assert m['deck_sha256'] == digest(dest/'lineage.inp') and m['hook_sha256'] == digest(dest/'lineage.f'), state
    return dest


def collect(root, name, runs, histories, *, energy_max=260., source_root=None):
    edges = np.linspace(1., energy_max, 501)
    centers = (edges[:-1]+edges[1:])/2
    paths, counts, weighted = np.asarray([score(p/'lineage001_PRIMARY_REMOVAL.csv',centers) for p in runs]).sum(axis=0)
    assert np.all(paths > 0), (name, 'Energy groups without measured path', centers[paths <= 0])
    sigma = weighted / paths
    poisson_se = np.divide(np.sqrt(counts), paths, out=np.full_like(paths, np.nan), where=counts > 0)
    rel_se = np.divide(100., np.sqrt(counts), out=np.full_like(paths, np.nan), where=counts > 0)
    zero_upper = np.divide(-np.log(.05), paths, out=np.full_like(paths, np.nan), where=counts == 0)
    dest = root / name
    dest.mkdir(exist_ok=True)
    table = dest / 'primary_sigma101_gpu500_cm_inverse.txt'
    np.savetxt(table, sigma, fmt='%.17g')
    np.savetxt(dest/'sigma101_bins.csv', np.column_stack([edges[:-1], edges[1:], centers, paths, counts,
        weighted, sigma, poisson_se, rel_se, zero_upper]), delimiter=',', comments='',
        header='E_low_MeV,E_high_MeV,energy_MeV,weighted_path_cm,events101,weighted_101,sigma101_cm_inverse,'
               'poisson_SE_cm_inverse,relative_poisson_SE_percent,zero_events_95pct_upper_cm_inverse')
    provenance = {} if source_root is None else {'source_run_root':str(source_root)}
    material.write(dest/'manifest.json', dict(material=name, density_g_cm3=material.DENSITY[name],
        energy_groups=len(centers), energy_edges_MeV=[float(edges[0]), float(edges[-1])], group_width_MeV=(energy_max-1.)/500,
        calibration_beams_MeV=list(BEAMS), histories_per_run=histories, total_histories=histories*len(runs),
        total_101=int(counts.sum()), zero_event_bins=int(np.count_nonzero(counts == 0)),
        bins_with_fewer_than_100_events=int(np.count_nonzero(counts < 100)),
        first_last_positive_bins_MeV=centers[np.flatnonzero(counts > 0)[[0,-1]]].tolist(),
        calibration_method='Pool weighted primary ICODE 101 events and weighted actual primary path within the specified bins, then take their ratio. No interpolation, extrapolation or IDD fit.',
        uncertainty='Counting-only Poisson approximation with unit weights. Zero-event bins report a one-sided 95% upper limit rather than a relative standard error.',
        table_sha256=digest(table), runs={str(p.relative_to(source_root or root)):digest(p/'manifest.json') for p in sorted(runs)},
        **provenance))
    print(f'WROTE {table}: 500 sampled groups, {int(counts.sum()):,} ICODE 101 events; {int(np.count_nonzero(counts == 0))} zero-event groups', flush=True)


def paired_input_check(jobs, histories):
    assert len(jobs) == len({seed for _, _, seed in jobs}) == 10
    for name, beam, seed in jobs:
        previous = OUT/'fluka'/name/str(beam)/str(seed)
        deck, hook = inputs(name, beam, seed, histories)
        old_deck = (previous/'lineage.inp').read_text()
        old_hook = (previous/'lineage.f').read_text()
        assert old_deck.replace('START       300000.0', 'START       600000.0', 1) == deck, previous
        assert old_hook.replace('NHIST=300000', 'NHIST=600000', 1) == hook, previous
        assert json.loads((previous/'manifest.json').read_text())['histories'] == NORMAL_HISTORIES


def compare_paired_water(runs):
    from compare_fresh_water_sigma101 import stats

    for new in runs:
        previous = OUT/new.relative_to(WATER_600K)
        l300, n300, _ = score(previous/'lineage001_PRIMARY_REMOVAL.csv')
        l600, n600, _ = score(new/'lineage001_PRIMARY_REMOVAL.csv')
        assert np.all(l600 >= l300) and np.all(n600 >= n300), new
    hist = {}
    for n, root in ((300_000,OUT),(600_000,WATER_600K)):
        data = np.genfromtxt(root/'water/sigma101_bins.csv',delimiter=',',names=True)
        np.testing.assert_allclose(data['energy_MeV'],CENTERS,atol=1e-10,rtol=0)
        hist[n] = (data['sigma101_cm_inverse'], data['events101'])
    a,n = hist[300_000]
    b,m = hist[600_000]
    select = (CENTERS >= 20.) & (CENTERS <= 230.)
    material.write(WATER_600K/'water/paired_300k_600k_comparison.json',dict(
        old_table=str(OUT/'water/primary_sigma101_gpu500_cm_inverse.txt'),
        seed_policy='Same input and seed per corresponding job, increased START histories; do not pool the two tables as independent samples.',
        total_events_101={str(k):int(v[1].sum()) for k,v in hist.items()},
        window_MeV=[20,230],
        median_bin_counting_relative_SE_percent={str(k):float(np.median(100/np.sqrt(v[1][select]))) for k,v in hist.items()},
        relative_reference='300k per job table',
        differences=stats(CENTERS[select],b[select],a[select])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--water-paired-600k', action='store_true', help='extend each archived Water seed run to 600k histories in a separate directory')
    mode.add_argument('--water-230-paired-600k', action='store_true', help='rerun the paired 600k histories and tally in 500 groups on 1–230 MeV')
    args = parser.parse_args()
    water_only = args.water_paired_600k or args.water_230_paired_600k
    histories = 1000 if args.smoke else 600_000 if water_only else NORMAL_HISTORIES
    root = OUT/'smoke' if args.smoke else WATER_230_600K if args.water_230_paired_600k else WATER_600K if water_only else OUT
    energy_max = 230. if args.water_230_paired_600k else 260.
    names = ('water',) if water_only else tuple(MATERIAL_CASE)
    jobs = []
    for i, name in enumerate(names):
        for j, beam in reversed(list(enumerate(BEAMS))):
            if args.smoke and beam != max(BEAMS):
                continue
            for seed_index in ([1] if args.smoke else [1, 2]):
                seed = (9260000 if args.smoke else 8260000) + 10000*i + 100*j + seed_index
                jobs.append((name, beam, seed))
    if args.water_paired_600k:
        paired_input_check(jobs,histories)
    runs = {name: [] for name in names}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(run, root, *j, histories, energy_max=energy_max) for j in jobs]):
            path = f.result()
            runs[path.parents[1].name].append(path)
    if args.smoke:
        for name, paths in runs.items():
            ell, n, _ = score(paths[0]/'lineage001_PRIMARY_REMOVAL.csv')
            assert np.all(ell > 0) and n[-20:].sum() > 0, (name, ell[-20:], n[-20:])
        print('Smoke passed: both materials have primary path in all 500 groups and ICODE 101 events near 260 MeV.', flush=True)
    else:
        for name, paths in runs.items():
            collect(root, name, paths, histories, energy_max=energy_max)
        if args.water_paired_600k:
            compare_paired_water(runs['water'])


if __name__ == '__main__':
    main()
