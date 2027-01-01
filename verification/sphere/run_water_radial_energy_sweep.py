#!/usr/bin/env python3
"""Water C/C′ radial sweep with identical sphere scoring and a Water100 repeat."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import run_four_case_dual_angle11 as baseline

ARCHIVE = baseline.OUT
OUT = baseline.helper.OUT / 'water-energy-sweep-radial-angle11'
RADIAL = baseline.GEOMETRIES['radial']
ENERGIES = (100, 150, 180, 230)
COLUMNS = ('AB_depth_cm', 'GPU_primary', 'GPU_total', 'FLUKA_BEAMPART_primary',
           'FLUKA_BEAMPART_primary_plus_matched_chart')
read = baseline.helper.table
write = baseline.helper.write


def fluka_reference(energy, root):
    case = f'water{energy}'
    scores = []
    for side, geometry in RADIAL.items():
        for seed in baseline.helper.SEEDS:
            run = root / case / 'fluka' / 'radial' / side / str(seed)
            status = json.loads((run / 'status.json').read_text())
            if (status['state'] != 'complete' or status['histories'] != 200000
                    or status['material'] != 'water' or status['energy_MeV'] != energy
                    or status['geometry'] != geometry.metadata()):
                raise ValueError(f'Unexpected FLUKA input or status: {run}')
            a = read(run / 'idd.csv')
            np.testing.assert_array_equal(a['depth_cm'], baseline.helper.X)
            scores.append((a['beam_primary'], a['beam_primary'] + a['chart']))
    return np.mean(scores, axis=0).T


def score_gpu(energy, root):
    name = 'gpu_water230_tables' if energy == 230 else 'gpu'
    folder = root / f'water{energy}' / name / 'radial'
    run = folder / 'C'
    birth = read(run / 'joint_birth_ledger.csv')
    if birth['gpu_E'][0] <= 0:
        raise ValueError(f'No transported 101 births at entrance: {run}')
    p = read(run / 'dose_components_audit.csv')['primary_continuous']
    s = read(run / 'secondary_score_partition.csv')['secondary_continuous']
    beam = read(run / 'idd_beam.csv')
    np.testing.assert_allclose(beam['primary'], p, atol=2e-9, rtol=0)
    np.testing.assert_allclose(beam['total'], p+s, atol=2e-9, rtol=0)
    ab = read(run / 'idd_AB.csv')
    for part in ('primary', 'total'):
        np.testing.assert_allclose(ab[part].sum(), beam[part].sum(), atol=1e-7, rtol=0)
        np.testing.assert_array_equal(ab[part], read(folder / 'Cprime' / 'idd_AB.csv')[part])
    return np.column_stack([ab['primary'], ab['total']])


def crossing(x, y, frac, distal):
    peak = y.argmax()
    level = frac*y[peak]
    if distal:
        i = peak + np.flatnonzero(y[peak:] < level)[0]
    else:
        i = 1 + np.flatnonzero(y[:peak] < level)[-1]
    return float(x[i-1] + (x[i]-x[i-1])*(level-y[i-1])/(y[i]-y[i-1]))


def metrics(x, gpu, fluka):
    result = {}
    for i, part in enumerate(('primary', 'total')):
        g, f = gpu[:, i], fluka[:, i]
        gmax, fmax = g.max(), f.max()
        peak_depth = x[f.argmax()]
        delta = 100*(g/gmax - f/fmax)
        regions = {}
        for label, mask in (('0–18 cm', x < 18), ('0–40 cm', x < 40),
                            ('10–75% of FLUKA peak depth', (x > .10*peak_depth) & (x < .75*peak_depth))):
            regions[label] = dict(mae_pp=float(abs(delta[mask]).mean()),
                                  rmse_pp=float(np.sqrt(np.mean(delta[mask]**2))),
                                  common_fluka_peak_mae_pp=float(100*np.mean(abs(g[mask]-f[mask]))/fmax))
        result[part] = dict(gpu_peak=float(gmax), fluka_peak=float(fmax),
                            peak_bias_percent=float(100*(gmax/fmax-1)),
                            gpu_peak_cm=float(x[g.argmax()]), fluka_peak_cm=float(peak_depth),
                            gpu_peak80_width_cm=crossing(x,g,.8,True)-crossing(x,g,.8,False),
                            fluka_peak80_width_cm=crossing(x,f,.8,True)-crossing(x,f,.8,False),
                            gpu_distal_R80_cm=crossing(x,g,.8,True), fluka_distal_R80_cm=crossing(x,f,.8,True),
                            regions=regions)
    return result


def summarize(energy, gpu_root, fluka_root):
    case = f'water{energy}'
    x = baseline.helper.X
    gpu, fluka = score_gpu(energy, gpu_root), fluka_reference(energy, fluka_root)
    data = np.column_stack([x, gpu, fluka])
    if energy in (100, 230):
        old = read(ARCHIVE / case / f'{case}_radial_dual_idd.csv')
        old = np.column_stack([old[k] for k in COLUMNS])
        np.testing.assert_allclose(data, old, atol=1e-8, rtol=0)
        print(f'{case}: maximum absolute difference from published CSV = {np.max(abs(data-old)):.3g}', flush=True)
    folder = OUT / case
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / f'{case}_radial_dual_idd.csv', data, delimiter=',', comments='', header=','.join(COLUMNS))
    result = metrics(x, gpu, fluka)
    write(folder / 'metrics.json', result)
    baseline.plot_case(folder, case, 'radial', x, gpu, fluka, result)
    print(f'{case}: total peak {result["total"]["peak_bias_percent"]:+.3f}%, '
          f'0–18 cm MAE {result["total"]["regions"]["0–18 cm"]["mae_pp"]:.3f} pp', flush=True)
    return result


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    baseline.OUT = OUT
    table_hashes = {}
    for energy in ENERGIES:
        _, _, digests = baseline.physics_tables(f'water{energy}', 'water', energy)
        table_hashes[energy] = digests
    write(OUT / 'inputs.json', dict(geometry={k:g.metadata() for k,g in RADIAL.items()},
                                   gpu_table_hashes=table_hashes, archived_reference=str(ARCHIVE)))
    results = {230: summarize(230, ARCHIVE, ARCHIVE)}
    with ThreadPoolExecutor(max_workers=8) as cpu:
        fluka = {energy: [cpu.submit(baseline.run_fluka, f'water{energy}', 'water', float(energy), 1.,
                                    'radial', side, geometry, seed)
                          for side, geometry in RADIAL.items() for seed in baseline.helper.SEEDS]
                 for energy in (150, 180)}
        for energy in (180, 150, 100):
            for side, geometry in RADIAL.items():
                print(f'Water{energy} GPU {side}: starting or checking saved run', flush=True)
                baseline.run_gpu(f'water{energy}', 'water', float(energy), 1., 'radial', side, geometry)
            for future in fluka.get(energy, ()):
                future.result()
            results[energy] = summarize(energy, OUT, ARCHIVE if energy==100 else OUT)
            write(OUT / 'metrics.json', results)
    plot_report(OUT, results)



def verify_and_plot():
    """Audit completed runs and refresh the report without running either solver."""
    root = OUT
    results = {int(e): v for e, v in json.loads((root / 'metrics.json').read_text()).items()}
    if set(results) != set(ENERGIES):
        raise ValueError('The energy sweep is incomplete')

    def run_path(e, archive=False):
        return ((ARCHIVE if archive else root) / f'water{e}' /
                ('gpu_water230_tables' if e == 230 else 'gpu') / 'radial' / 'C')

    def manifest(p, normalize_energy):
        m = json.loads((p / 'manifest.json').read_text())
        cmd = m['command']
        cmd[cmd.index('--output-dir')+1] = '<output>'
        if normalize_energy:
            cmd[cmd.index('--energy')+1] = '<energy>'
            m.pop('energy_MeV')
        return m

    comparison = manifest(run_path(230, archive=True), True)
    coefficient_files = ('stopping_faces_audit.csv', 'straggling_audit.csv', 'sigma101_coefficients.csv')
    hashes = {name: baseline.helper.digest(run_path(230, archive=True) / name)
              for name in coefficient_files}
    for e in (150, 180):
        p = run_path(e)
        if (manifest(p, True) != comparison or any(baseline.helper.digest(p / name) != sha
                                                    for name, sha in hashes.items())):
            raise ValueError(f'Unexpected input or coefficient difference for Water{e}')
    new100 = manifest(run_path(100), False)
    old100 = manifest(run_path(100, archive=True), False)
    # The older Water100 manifest predates binary/input hashes. Check every
    # recorded field, plus coefficient audits emitted by the original solver.
    if (any(new100.get(k) != v for k, v in old100.items())
            or any(baseline.helper.digest(run_path(100) / name)
                   != baseline.helper.digest(run_path(100, archive=True) / name)
                   for name in coefficient_files)):
        raise ValueError('The Water100 rerun does not have the original solver inputs')

    reproduction = {}
    for e in (100, 230):
        csv_path = f'water{e}/water{e}_radial_dual_idd.csv'
        old = read(ARCHIVE / csv_path)
        new = read(root / csv_path)
        reproduction[e] = {}
        for k in COLUMNS:
            np.testing.assert_allclose(new[k], old[k], atol=1e-8, rtol=0)
            reproduction[e][k] = float(np.max(abs(new[k]-old[k])))
        print(f'Water{e} maximum archive difference: {max(reproduction[e].values()):.3g}')
    write(root / 'verification.json', dict(archive_max_abs_difference=reproduction,
                                          shared_150_180_230_coefficient_hashes=hashes,
                                          solver_binary_sha256=comparison['binary_sha256']))
    plot_report(root, results)


if __name__ == '__main__':
    from water_radial_energy_sweep_report import plot_report
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true',
                        help='verify completed runs and regenerate the PDF without running jobs')
    if parser.parse_args().report_only:
        verify_and_plot()
    else:
        run()
