#!/usr/bin/env python3
"""Water 100--320 MeV sweep on the active paper-T/no-jump sigma101 baseline."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

import analyze_water230_source_lineage as lineage
import run_sigma101_material_cases as sigma
from run_water230_chart_deposition import hooks as original_hooks
from run_water230_full_fine_t import digest

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/water330-energy-sweep-20261228'
# Keep completed decks from the original, mismatched reference out of the cache.
REFERENCE_DIR = OUT / 'fluka/reference_sigmaE1'
REPORT_DIR = OUT / 'analysis/corrected_sigmaE1'
BEAMS = (100, 150, 200, 230, 280, 320)
NG, EMIN, H, NANGLE = 700, 1.0, .518, 11
X = (np.arange(2000) + .5) * .02
REF_SEEDS = {e: (3400000 + e * 10 + 1, 3400000 + e * 10 + 2) for e in BEAMS}
HISTORIES = 200000
FLUKA = sigma.FLUKA


def momentum_fwhm_for_one_mev(beam):
    """Convert sigma of kinetic energy to momentum FWHM in GeV/c."""
    mass_mev = 938.27231
    beta = math.sqrt(beam * (beam + 2 * mass_mev)) / (beam + mass_mev)
    return math.sqrt(8 * math.log(2)) / (1000 * beta)


def configure():
    import build_water230_joint_source as joint
    sigma.WORK = OUT
    for module in (lineage, joint, sigma):
        module.NG, module.EMIN, module.H = NG, EMIN, H
        module.CENTERS = EMIN + (np.arange(NG) + .5) * H
    joint.EDGES = EMIN + np.arange(NG + 1) * H

    def high_hooks(histories):
        value = original_hooks(histories)
        assert value.count('NBIN=500') == 1 and value.count('EMAX=260.0D0') == 1
        value = value.replace('NBIN=500', f'NBIN={NG}', 1)
        return value.replace('EMAX=260.0D0', f'EMAX={EMIN + NG * H:.1f}D0', 1)

    base_deck = sigma.deck
    def common_one_MeV_deck(case, beam, seed, histories):
        value = base_deck('water230', beam, seed, histories)
        line, = [v for v in value.splitlines() if v.startswith('BEAM ')]
        # Negative WHAT(2) selects a Gaussian with the supplied momentum FWHM.
        width = momentum_fwhm_for_one_mev(beam)
        changed = line[:10] + f'{-beam / 1000.:10.4f}' + f'{-width:10.7f}' + line[30:]
        assert len(changed) == len(line)
        return value.replace(line, changed, 1)
    sigma.hooks = high_hooks
    sigma.deck = common_one_MeV_deck


def setup_solver():
    source = OUT / 'source700'
    archive = ROOT / 'results/sigma101-material-cases-20261217/source'
    if not source.exists():
        import shutil
        shutil.copytree(archive, source)
    file = source / 'src/bfpm_solver.cu'
    text = file.read_text()
    replacements = (
        ('grid.Ng != 500', 'grid.Ng != 700'),
        ('grid.Ng!=500', 'grid.Ng!=700'),
        ('Expected 500 nonnegative primary sigma101 rates in cm^-1', 'Expected 700 nonnegative primary sigma101 rates in cm^-1'),
        ('Primary sigma101 table requires the water/bone 500-group setup', 'Primary sigma101 table requires the water/bone 700-group sweep setup'),
    )
    for before, after in replacements:
        text = text.replace(before, after)
    hardcoded = '        const int capture_steps[] = {300,1000,1400,1500,1550,1600,1620,1628,1635,1645,1660,1700};\n        if(std::find(std::begin(capture_steps),std::end(capture_steps),step+1)!=std::end(capture_steps)) {'
    dynamic = '''        static const std::vector<int> capture_steps = [] {
            std::vector<int> result;
            const char* text = std::getenv("BFPN_NUMBER_AUDIT");
            if (!text) return result;
            std::istringstream input(text);
            int value = 0;
            while (input >> value) if (value > 0) result.push_back(value);
            std::sort(result.begin(), result.end());
            result.erase(std::unique(result.begin(), result.end()), result.end());
            return result;
        }();
        if (std::binary_search(capture_steps.begin(),capture_steps.end(),step+1)) {'''
    if hardcoded in text:
        text = text.replace(hardcoded, dynamic)
    elif dynamic not in text:
        raise RuntimeError('Could not patch the hardcoded primary crossing planes')
    file.write_text(text)
    config = source / 'include/config.hpp'
    ctext = config.read_text()
    if 'constexpr double LG = 259.0;' in ctext:
        ctext = ctext.replace('constexpr double LG = 259.0;', f'constexpr double LG = {NG * H:.1f};')
    elif f'constexpr double LG = {NG * H:.1f};' not in ctext:
        raise RuntimeError('Could not identify the energy-domain constant for the 700-group grid')
    config.write_text(ctext)
    build = OUT / 'build700'
    build.mkdir(parents=True, exist_ok=True)
    with (OUT / 'build700.log').open('w') as log:
        subprocess.run(['cmake', '-S', str(ROOT), '-B', str(build), f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc', '-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'], stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run(['cmake', '--build', str(build), '--target', 'bfp_full_metric_solver', '-j', '6'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return build / 'bfp_full_metric_solver'


def prepare_data():
    source = sigma.EXTERNAL / 'BFPn_CPU_Solver/water'
    target = OUT / 'input/data700'
    target.mkdir(parents=True, exist_ok=True)
    centers = EMIN + (np.arange(NG) + .5) * H
    base_centers = 1 + (np.arange(500) + .5) * H
    total = np.loadtxt(source / 'cross_total.txt')
    np.savetxt(target / 'cross_total.txt', np.interp(centers, base_centers, total,
              left=total[0], right=total[-1]), fmt='%.17g')
    raw = np.loadtxt(source / 'data_cross.txt')
    raw_centers = 1 + (np.arange(raw.shape[0]) + .5) * H
    fitted = np.column_stack([np.interp(centers, raw_centers, raw[:, j], left=raw[0, j], right=0.)
                              for j in range(3)])
    for j in range(3):
        good = np.flatnonzero(raw[:, j] > 0)
        assert len(good)
        tail = raw[good[-30:], j] if len(good) >= 30 else raw[good, j]
        fitted[centers > raw_centers[-1], j] = float(np.median(tail))
    np.savetxt(target / 'data_cross.txt', fitted, fmt='%.12g', delimiter='\t')
    (OUT / 'input/data700_manifest.json').write_text(json.dumps({
        'groups': NG, 'energy_min_MeV': EMIN, 'group_width_MeV': H,
        'cross_total': 'regridded from the fixed water baseline table; held at its final value above 260 MeV',
        'data_cross': 'baseline water table regridded without changing in-range values; above 259 MeV, each parameter is held at the median of the last 30 positive tabulated values',
        'caveat': 'High-energy angular-kernel and secondary-loss inputs are extrapolated because the fixed baseline tables stop near 260 MeV. This is recorded as an input-domain limitation for the 280/320 MeV cases.'}, indent=2) + '\n')
    return target


def run_references(beams=BEAMS):
    jobs = []
    for beam in beams:
        case = f'water{beam}'
        for seed in REF_SEEDS[beam]:
            jobs.append(('water230', beam, seed, HISTORIES, REFERENCE_DIR / case / str(seed)))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(sigma.fluka_one, job) for job in jobs]
        for fut in futures:
            fut.result()


def fluka_curves(beam):
    arrays = []
    weights = []
    for seed in REF_SEEDS[beam]:
        ref = REFERENCE_DIR / f'water{beam}' / str(seed)
        status = json.loads((ref / 'status.json').read_text())
        card, = (line for line in (ref / 'lineage.inp').read_text().splitlines() if line.startswith('BEAM '))
        assert status['complete'] and status['histories'] == HISTORIES and status['beam_MeV'] == beam
        assert float(card[10:20]) == -beam / 1000
        assert card[20:30].strip() == f'{-momentum_fwhm_for_one_mev(beam):.7f}'
        d = np.genfromtxt(ref / 'dose.csv', delimiter=',', names=True)
        np.testing.assert_allclose(d['depth_cm'].reshape(-1, 2).mean(1), X, atol=1e-12, rtol=0)
        arrays.append(d)
        weights.append(HISTORIES)
    def avg(key):
        return np.average([a[key].reshape(-1, 2).mean(1) for a in arrays], axis=0, weights=weights)
    primary = avg('beam_primary')
    total = primary + avg('chart')
    return primary, total


def run_gpu(beam, binary, data):
    key = f'water{beam}'
    out = OUT / 'gpu' / key
    out.mkdir(parents=True, exist_ok=True)
    sigma_table = OUT / 'input/water330_primary_sigma101_cm_inverse.txt'
    birth = OUT / 'input/joint_source_angle11.bin'
    assert len(np.loadtxt(sigma_table)) == NG and birth.is_file()
    command = [str(binary), '2000', '--ny', '14', '--nz', '14', '--ng', str(NG),
        '--nmu', str(NANGLE), '--nom', str(NANGLE), '--time', '40', '--lx', '40', '--ly', '8', '--lz', '8',
        '--lu', '2', '--lv', '2', '--sigma-e', '1', '--sigma-yz', '0.3', '--energy-min', '1',
        '--energy', str(beam), '--material', 'water', '--data', str(data), '--energy-model', 'eq15',
        '--eq15-straggling', '--paper-strict', '--normalize-initial-mass', '--trapezoidal-yz',
        '--cache-strict-energy-factors', '--no-cross-section-calibration', '--no-bone-stopping-correction',
        '--no-bone-straggling-correction', '--no-spatial-clipping', '--profile-steps', '--output-dir', str(out),
        '--projected-source-weak-form', '--stopping-table',
        str(OUT / 'fluka/water330_GETLET/water330_PWATER_GETLET.csv'),
        '--save-energy-moments']
    primary_ref, _ = fluka_curves(beam)
    peak = float(X[np.argmax(primary_ref)])
    audit_depths = sorted(set(max(1, round(peak * f / .02)) for f in (.5, .75, .9, .98, 1.0)))
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    env.update({'BFPN_WATER230_PRIMARY_SIGMA101': str(sigma_table),
                'BFPN_JOINT_BIRTH_SOURCE': str(birth),
                'BFPN_NUMBER_AUDIT': ' '.join(map(str, audit_depths))})
    manifest = {'case': key, 'beam_energy_MeV': beam, 'command': command,
                'environment': {k: v for k, v in env.items() if k.startswith('BFPN_')},
                'T': 'paper Eq. (27), generated by --eq15-straggling', 'primary_elastic_jump': False,
                'sigma101_sha256': digest(sigma_table), 'matched_101_birth_sha256': digest(birth),
                'grid': {'Ng': NG, 'dg_MeV': H, 'angles': [NANGLE, NANGLE]},
                'primary_crossing_audit_steps': audit_depths,
                'material_table_extension': json.loads((OUT / 'input/data700_manifest.json').read_text())}
    (out / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    logpath = out / 'run.log'
    print(f'START GPU {key}: 700 groups, paper T, no jump', flush=True)
    with logpath.open('w') as log:
        proc = subprocess.Popen(['stdbuf', '-oL', *command], cwd=out, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
        last = time.monotonic()
        while proc.poll() is None:
            time.sleep(5)
            if time.monotonic() - last > 60:
                log.flush()
                lines = logpath.read_text(errors='replace').splitlines()
                step = next((v for v in reversed(lines) if v.startswith('Step ')), '')
                print(f'PROGRESS GPU {key}: {step}', flush=True)
                last = time.monotonic()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
    text = logpath.read_text(errors='replace')
    if 'Solver completed.' not in text or 'Step 2000, t = 40/40' not in text:
        raise RuntimeError(f'Incomplete GPU run {key}')
    print(f'DONE GPU {key}', flush=True)


def run_crossing_audits(binary, data):
    sigma_table = OUT / 'input/water330_primary_sigma101_cm_inverse.txt'
    for beam in BEAMS:
        key = f'water{beam}'
        primary_ref, _ = fluka_curves(beam)
        peak = float(X[np.argmax(primary_ref)])
        depths = sorted(set(max(1, round(peak * f / .02)) for f in (.5, .75, .9, .98, 1.0)))
        steps = min(2000, max(depths))
        length = steps * .02
        out = OUT / 'crossing_audit' / key
        out.mkdir(parents=True, exist_ok=True)
        cmd = [str(binary), str(steps), '--ny','14','--nz','14','--ng',str(NG),'--nmu',str(NANGLE),'--nom',str(NANGLE),
            '--time',str(length),'--lx',str(length),'--ly','8','--lz','8','--lu','2','--lv','2','--sigma-e','1',
            '--sigma-yz','0.3','--energy-min','1','--energy',str(beam),'--material','water','--data',str(data),
            '--energy-model','eq15','--eq15-straggling','--paper-strict','--normalize-initial-mass','--trapezoidal-yz',
            '--cache-strict-energy-factors','--no-cross-section-calibration','--no-bone-stopping-correction',
            '--no-bone-straggling-correction','--no-spatial-clipping','--profile-steps','--output-dir',str(out),
            '--projected-source-weak-form','--stopping-table',str(OUT/'fluka/water330_GETLET/water330_PWATER_GETLET.csv'),
            '--primary-only']
        env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
        env['BFPN_WATER230_PRIMARY_SIGMA101']=str(sigma_table)
        env['BFPN_NUMBER_AUDIT']=' '.join(map(str,depths))
        manifest={'beam_MeV':beam,'primary_only':True,'depth_steps':steps,'sampled_steps':depths,
                  'sampled_depth_cm':[v*.02 for v in depths],'command':cmd,'environment':{k:v for k,v in env.items() if k.startswith('BFPN_')},
                  'same_sigma101_sha256':digest(sigma_table),'dose_solver':'same paper-T/no-jump baseline, primary-only to save time'}
        (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        logpath=out/'run.log'
        with logpath.open('w') as log:
            proc=subprocess.run(['stdbuf','-oL',*cmd],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode: raise subprocess.CalledProcessError(proc.returncode,cmd)
        spectrum=np.genfromtxt(out/'primary_crossing_spectrum.csv',delimiter=',',names=True)
        actual=np.unique(spectrum['depth_cm'])
        expected=np.asarray(depths)*.02
        np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)
        print(f'DONE CROSSING {key}: steps={depths}',flush=True)


def observed_bragg_peak(curve):
    """Require an interior maximum and a distal fall within the scored depth."""
    return X[curve.argmax()] < 39.5 and curve[-1] < .8 * curve.max()


def metrics_and_report():
    rows, crossings, crossing_peak_rows, curves = [], [], [], {}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for beam in BEAMS:
        key = f'water{beam}'
        out = OUT / 'gpu' / key
        g = np.genfromtxt(out / 'dose_components_audit.csv', delimiter=',', names=True)
        s = np.genfromtxt(out / 'secondary_score_partition.csv', delimiter=',', names=True)
        np.testing.assert_allclose(g['depth_cm'] - .01, X, atol=2e-11, rtol=0)
        np.testing.assert_allclose(s['depth_cm'] - .01, X, atol=2e-11, rtol=0)
        gpu_primary = g['primary_continuous']
        gpu_total = gpu_primary + s['secondary_continuous']
        ref_primary, ref_total = fluka_curves(beam)
        curves[beam] = (gpu_primary, gpu_total, ref_primary, ref_total)
        np.savetxt(REPORT_DIR / f'water{beam}_idd.csv',
                   np.column_stack([X, gpu_primary, ref_primary, gpu_total, ref_total]),
                   delimiter=',', comments='', header='depth_cm,GPU_primary,FLUKA_primary,GPU_total,FLUKA_total')
        for name, model, ref in (('primary', gpu_primary, ref_primary), ('total', gpu_total, ref_total)):
            delta = model - ref
            peak_observed = observed_bragg_peak(model) and observed_bragg_peak(ref)
            maximum_ref = float(ref.max())
            same_scale = 100 * delta / maximum_ref
            if peak_observed:
                pp = 100 * (np.maximum(model, 0) / model.max() - np.maximum(ref, 0) / maximum_ref)
                norm_mae, norm_rmse = float(np.mean(abs(pp))), float(np.sqrt(np.mean(pp * pp)))
            else:
                norm_mae, norm_rmse = None, None
            rows.append({'beam_MeV': beam, 'score': name, 'Bragg_peak_observed_in_both': peak_observed,
                         'FLUKA_BEAM_WHAT2_GeV_per_c': f'{-momentum_fwhm_for_one_mev(beam):.7f}',
                         'FLUKA_histories': len(REF_SEEDS[beam]) * HISTORIES,
                         'MAE_MeV_cm': float(np.mean(abs(delta))),
                         'RMSE_MeV_cm': float(np.sqrt(np.mean(delta * delta))),
                         'MAE_over_FLUKA_window_max_pp': float(np.mean(abs(same_scale))),
                         'RMSE_over_FLUKA_window_max_pp': float(np.sqrt(np.mean(same_scale * same_scale))),
                         'MAE_own_peak_normalized_pp': norm_mae, 'RMSE_own_peak_normalized_pp': norm_rmse,
                         'raw_peak_bias_percent': float(100 * (model.max() / maximum_ref - 1)) if peak_observed else None,
                         'GPU_peak_depth_cm': float(X[np.argmax(model)]) if peak_observed else None,
                         'FLUKA_peak_depth_cm': float(X[np.argmax(ref)]) if peak_observed else None})
        cross_path = OUT / 'crossing_audit' / key / 'primary_crossing_spectrum.csv'
        cross = np.genfromtxt(cross_path, delimiter=',', names=True)
        peak_depth = float(X[np.argmax(ref_primary)]) if observed_bragg_peak(ref_primary) else None
        rows_at_depth = []
        for z in sorted(set(cross['depth_cm'])):
            cn = float(cross['number_current'][cross['depth_cm'] == z].sum())
            rows_at_depth.append((float(z), cn))
            crossings.append({'beam_MeV': beam, 'depth_cm': float(z),
                              'depth_over_FLUKA_primary_peak': float(z / peak_depth) if peak_depth is not None else None,
                              'number_current_per_incident': cn,
                              'percent_of_incident_primary': 100 * cn})
        if peak_depth is not None:
            nearest = min(rows_at_depth, key=lambda item: abs(item[0] - peak_depth))
            crossing_peak_rows.append({'beam_MeV': beam, 'FLUKA_primary_peak_depth_cm': peak_depth,
                                       'nearest_audit_depth_cm': nearest[0],
                                       'number_current_per_incident_near_peak': nearest[1],
                                       'percent_of_incident_primary_near_peak': 100 * nearest[1]})
    metrics_file = REPORT_DIR / 'water_energy_sweep_metrics.csv'
    with metrics_file.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with (REPORT_DIR / 'water_energy_primary_crossings.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(crossings[0]))
        w.writeheader(); w.writerows(crossings)
    with (REPORT_DIR / 'water_energy_primary_crossings_at_peak.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(crossing_peak_rows[0]))
        w.writeheader(); w.writerows(crossing_peak_rows)
    with PdfPages(REPORT_DIR / 'water_energy_sweep_idd.pdf') as pdf:
        for beam in BEAMS:
            gp, gt, fp, ft = curves[beam]
            fig, ax = plt.subplots(2, 2, figsize=(11.69, 8.27), layout='constrained')
            title = (f'Water {beam} MeV | 700 groups, 11×11, paper T(E), no jump'
                     '\nFLUKA: corrected 1 MeV beam energy spread')
            if not observed_bragg_peak(fp):
                title += ' | Bragg peak beyond 40 cm'
            fig.suptitle(title)
            for row, title, gy, fy in ((ax[0], 'Primary', gp, fp), (ax[1], 'Total: primary + matched 101', gt, ft)):
                row[0].plot(X, fy, 'k--', label='FLUKA')
                row[0].plot(X, gy, color='#187ca6', label='GPU')
                row[0].set(title=f'{title} · absolute', xlabel='Depth (cm)', ylabel='MeV/cm/proton')
                peak_observed = observed_bragg_peak(gy) and observed_bragg_peak(fy)
                yn = 100 * np.maximum(fy, 0) / fy.max()
                gn = 100 * np.maximum(gy, 0) / (gy.max() if peak_observed else fy.max())
                row[1].plot(X, yn, 'k--', label='FLUKA')
                row[1].plot(X, gn, color='#187ca6', label='GPU')
                caption = 'own peak normalized' if peak_observed else 'both scaled by FLUKA window maximum'
                row[1].set(title=f'{title} · {caption}', xlabel='Depth (cm)', ylabel='% of normalization value')
                for a in row:
                    a.grid(alpha=.25); a.legend()
            pdf.savefig(fig); plt.close(fig)
    print(f'REPORT {metrics_file}', flush=True)


def main():
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('references', 'gpu', 'crossings', 'report', 'all'))
    args = parser.parse_args()
    if args.stage in ('references', 'all'):
        run_references()
    if args.stage in ('gpu', 'all'):
        solver = setup_solver()
        data = prepare_data()
        for beam in BEAMS:
            run_gpu(beam, solver, data)
    if args.stage in ('crossings', 'all'):
        solver = setup_solver()
        data = prepare_data()
        run_crossing_audits(solver, data)
    if args.stage in ('report', 'all'):
        metrics_and_report()

if __name__ == '__main__':
    main()
