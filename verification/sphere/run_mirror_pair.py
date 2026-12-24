#!/usr/bin/env python3
"""Run two equally weighted mirror beams in a sphere, and combine AB IDD."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from fluka_reference import FLUKA, run_case
from run_sphere import HERE, ROOT, SphereGeometry


CASES = {
    'radial': (SphereGeometry(20, 10, 0), SphereGeometry(20, -10, 0)),
    'tilted': (SphereGeometry(20, 10, -5), SphereGeometry(20, -10, 5)),
}
SIDES = ('C', 'Cprime')
GRID = dict(nx=2000, ng=500, angles=13, ny=15, nz=15)
SIGMA_YZ = 0.3


def reference(output, installation, material, energy):
    tasks = []
    for case_index, (case, pair) in enumerate(CASES.items()):
        settings = argparse.Namespace(output=output/'fluka'/case, fluka=installation.resolve(),
            energy=energy, sigma_energy=1., histories=50_000, cycles=4, bins=GRID['nx'],
            sigma_yz=SIGMA_YZ, material=material)
        for side_index, (side, geometry) in enumerate(zip(SIDES, pair)):
            tasks.append((side, settings, geometry, 1231811 + 10000*case_index + 20000*side_index))
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(run_case, side, settings, geometry=geometry, seed=seed)
                for side, settings, geometry, seed in tasks]
        for job in jobs:
            job.result()


def gpu(output, binary, material, energy, *, physics_flags=(), validate=None):
    for case, pair in CASES.items():
        for side, geometry in zip(SIDES, pair):
            folder = output/'gpu'/case/side/case
            if validate and (folder/'run_manifest.json').is_file():
                validate(folder)
                continue
            print(f'GPU start {case}/{side}', flush=True)
            cmd = [sys.executable, str(HERE/'run_sphere.py'), '--binary', str(binary),
                '--output', str(output/'gpu'/case/side), '--incidence', case,
                '--radius', str(geometry.radius), '--source-angle-deg', str(geometry.source_angle_deg),
                '--tilt-deg', str(geometry.tilt_deg), '--material', material, '--energy', str(energy),
                '--sigma-yz', str(SIGMA_YZ), '--ly', '8', '--lz', '8']
            for flag, count in GRID.items():
                cmd.extend([f'--{flag}', str(count)])
            subprocess.run([*cmd,*physics_flags], cwd=ROOT, check=True)
            if validate:
                validate(folder)
            print(f'GPU finish {case}/{side}', flush=True)


def scored(root, filename, geometry, expected_columns, delimiter=None):
    manifest = json.loads((root/'run_manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError(f'Incomplete {root}')
    for key in ('radius_cm', 'C', 'direction'):
        np.testing.assert_allclose(manifest['geometry'][key], geometry.metadata()[key], atol=1e-12, rtol=0)
    values = np.loadtxt(root/filename, delimiter=delimiter, ndmin=2)
    if values.shape != (GRID['nx'], expected_columns) or not np.isfinite(values).all():
        raise ValueError(f'Invalid IDD in {root/filename}')
    edges = np.linspace(0, 2*geometry.radius, GRID['nx']+1)
    np.testing.assert_allclose(values[:, 0], (edges[:-1]+edges[1:])/2, atol=1e-10, rtol=0)
    return values


def combine_fluka(output, case, pair):
    combined = {}
    for channel in ('total', 'beam_primary', 'all_protons'):
        a,b = [scored(output/'fluka'/case/side, f'idd_{channel}.csv', geometry, 3, ',')
               for side,geometry in zip(SIDES,pair)]
        dose = (a[:, 1]+b[:, 1])/2
        se = np.hypot(a[:, 1]*a[:, 2]/100, b[:, 1]*b[:, 2]/100)/2
        combined[channel] = (a[:, 0], dose, se)
        np.savetxt(output/'fluka'/case/f'double_{channel}.csv',
            np.column_stack((a[:, 0], dose, se, 2*dose, 2*se)), delimiter=',', comments='',
            header='AB_depth_cm,dose_per_incident_proton,absolute_SE_per_incident_proton,dose_one_proton_per_beam,absolute_SE_one_proton_per_beam')
    return combined


def reference_beam(output):
    manifests = [json.loads((output/'fluka'/case/side/'run_manifest.json').read_text())
                 for case in CASES for side in SIDES]
    specs = {(m['material'], m['beam']['energy_MeV'], m['beam']['sigma_yz_cm'],
              m['beam']['nominal_sigma_energy_MeV']) for m in manifests}
    if len(specs) != 1:
        raise ValueError('FLUKA references have different material or beam settings')
    return specs.pop()


def plot_fluka(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    styles = {'radial': ('Toward the sphere center', '#14668d'),
              'tilted': ('Mirror beams tilted 5° from radial', '#b75023')}
    material, energy, _, _ = reference_beam(output)
    channels = (('total', 'Total dose (all particles)'), ('beam_primary', 'Primary dose (BEAMPART)'))
    curves = {(case, channel): np.loadtxt(output/'fluka'/case/f'double_{channel}.csv',
              delimiter=',', skiprows=1, usecols=(0, 1, 2), unpack=True)
              for case in CASES for channel, _ in channels}
    peaks = [x[dose.argmax()] for x, dose, _ in curves.values()]
    end = min(2*CASES['radial'][0].radius, np.ceil(max(peaks)+4))
    ymax = 5*np.ceil(max(np.max(dose+se) for _, dose, se in curves.values())/5)
    for case, (label, color) in styles.items():
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout='constrained',
                                 gridspec_kw={'width_ratios': (1.35, 1)})
        for row, (channel, title) in enumerate(channels):
            depth, dose, se = curves[case, channel]
            left, right = axes[row]
            left.set(title=title, xlim=(0, end), ylabel='IDD (MeV cm²/g per proton)')
            right.set(title='Bragg peak detail', xlim=(min(peaks)-.6, max(peaks)+.6))
            for ax in (left, right):
                ax.fill_between(depth, dose-se, dose+se, color=color, alpha=.17, linewidth=0)
                ax.plot(depth, dose, color=color, lw=1.65)
                ax.set_ylim(0, ymax)
                ax.grid(alpha=.22)
                if row == 1:
                    ax.set_xlabel('Depth along AB (cm)')
        fig.suptitle(f'FLUKA reference: {material.title()}, {energy:g} MeV | {label}\n'
                     'Equal Gaussian beams at C and C′ | Shading: ±1 standard error')
        for suffix in ('pdf', 'png'):
            fig.savefig(output/f'fluka_double_incidence_idd_{case}.{suffix}', dpi=180)
        plt.close(fig)


def compare(output, *, baseline=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    metrics = {}
    series = {}
    material, energy, sigma_yz, sigma_energy = reference_beam(output)
    for case,pair in CASES.items():
        ref = combine_fluka(output,case,pair)
        for side in SIDES:
            m = json.loads((output/'gpu'/case/side/case/'run_manifest.json').read_text())
            cmd = m['command']
            if (m['material'], float(cmd[cmd.index('--energy')+1]), m['source']['sigma_yz_cm'],
                    m['source']['sigma_energy_MeV']) != (material, energy, sigma_yz, sigma_energy):
                raise ValueError(f'Mismatched FLUKA and GPU scoring inputs: {case}/{side}')
        result = {}
        for channel, filename in (('total', 'idd_total_output.txt'), ('beam_primary', 'idd_output.txt')):
            a,b = [scored(output/'gpu'/case/side/case, filename, geometry, 2)
                   for side,geometry in zip(SIDES,pair)]
            depth,fluka,fluka_se = ref[channel]
            dose = (a[:, 1]+b[:, 1])/2
            delta = dose-fluka
            delta_norm = dose/dose.max()-fluka/fluka.max()
            result[channel] = dict(mae=float(np.mean(abs(delta))), rmse=float(np.sqrt(np.mean(delta**2))),
                peak_normalized_mae_percentage_points=float(100*np.mean(abs(delta_norm))),
                peak_normalized_rmse_percentage_points=float(100*np.sqrt(np.mean(delta_norm**2))),
                gpu_peak=float(dose.max()), fluka_peak=float(fluka.max()),
                gpu_peak_depth_cm=float(depth[dose.argmax()]), fluka_peak_depth_cm=float(depth[fluka.argmax()]),
                gpu_peak_absolute_mirror_delta=float(abs(a[:,1]-b[:,1]).max()))
            np.savetxt(output/'gpu'/case/f'double_{channel}.csv',
                np.column_stack((depth, dose, 2*dose, a[:,1], b[:,1])), delimiter=',', comments='',
                header='AB_depth_cm,dose_per_incident_proton,dose_one_proton_per_beam,C_dose_per_proton,Cprime_dose_per_proton')
            old_dose = None
            if baseline is not None:
                old_a,old_b = [scored(baseline/'gpu'/case/side/case, filename, geometry, 2)
                               for side,geometry in zip(SIDES,pair)]
                old_dose = (old_a[:,1]+old_b[:,1])/2
                old_delta = old_dose-fluka
                old_normalized = old_dose/old_dose.max()-fluka/fluka.max()
                result[channel]['previous_gpu'] = dict(mae=float(np.mean(abs(old_delta))),
                    rmse=float(np.sqrt(np.mean(old_delta**2))), gpu_peak=float(old_dose.max()),
                    gpu_peak_depth_cm=float(depth[old_dose.argmax()]),
                    peak_normalized_mae_percentage_points=float(100*np.mean(abs(old_normalized))),
                    peak_normalized_rmse_percentage_points=float(100*np.sqrt(np.mean(old_normalized**2))))
            series[case,channel] = (depth,fluka,fluka_se,dose,old_dose)
        metrics[case] = result
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    end = min(2*CASES['radial'][0].radius,
              np.ceil(max(x[max(ref.argmax(), gpu_dose.argmax())] for x,ref,_,gpu_dose,_ in series.values())+4))
    with PdfPages(output/'double_incidence_idd.pdf') as pdf:
        for normalized in (False, True):
            fig, axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
            for j,case in enumerate(CASES):
                for i,(channel,label) in enumerate((('beam_primary','Primary'),('total','Total'))):
                    x,ref,se,gpu_dose,old_dose = series[case,channel]
                    k_ref,k_gpu = (100/ref.max(),100/gpu_dose.max()) if normalized else (1,1)
                    ax = axes[i,j]
                    ax.plot(x,gpu_dose*k_gpu,label='GPU '+(label if old_dose is None else r'$\sigma_{101}$ + 101 births'),color='C0')
                    if old_dose is not None:
                        k_old = 100/old_dose.max() if normalized else 1
                        ax.plot(x,old_dose*k_old,label='Previous GPU '+label,color='C1',alpha=.85)
                    ax.plot(x,ref*k_ref,'k--',label='FLUKA '+label)
                    ax.fill_between(x,(ref-se)*k_ref,(ref+se)*k_ref,color='k',alpha=.15,label='FLUKA ±1 SE')
                    ax.set(title=f'{case.capitalize()} | {label}', xlabel='Depth along AB (cm)',
                        xlim=(0,end), ylabel='Fraction of own peak (%)' if normalized else 'IDD (MeV cm²/g per proton)')
                    ax.grid(alpha=.2)
                    ax.legend(fontsize=8)
            fig.suptitle(f'{material.title()}, {energy:g} MeV | mirror Gaussian beams at C and C′ | equal beam weights')
            pdf.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fluka','gpu','plot-fluka','compare'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fluka', type=Path, default=FLUKA)
    parser.add_argument('--binary', type=Path, default=HERE/'build-water100-mirror-yz15/build/bfp_full_metric_solver')
    parser.add_argument('--material', choices=('water','bone'), default='water')
    parser.add_argument('--energy', type=float, help='Kinetic energy in MeV (default: 100 for water, 230 for bone)')
    args = parser.parse_args()
    energy = args.energy if args.energy is not None else {'water':100.,'bone':230.}[args.material]
    if not np.isfinite(energy) or energy <= 0:
        parser.error('energy must be finite and positive')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'fluka':
        reference(out, args.fluka, args.material, energy)
        for case, pair in CASES.items():
            combine_fluka(out, case, pair)
    elif args.stage == 'gpu':
        gpu(out, args.binary.resolve(), args.material, energy)
    elif args.stage == 'plot-fluka':
        plot_fluka(out)
    else:
        compare(out)


if __name__ == '__main__':
    main()
