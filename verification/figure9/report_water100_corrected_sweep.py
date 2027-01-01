#!/usr/bin/env python3
"""Recalculate Water100 against FLUKA with the same 1 MeV spread as the GPU."""
import json

import matplotlib.pyplot as plt
import numpy as np

import run_water_energy_sweep as sweep


BEAM = 100
KEY = 'water100'
OUT = sweep.OUT / 'analysis' / 'water100-corrected'
GPU = sweep.OUT / 'gpu' / KEY
PREVIOUS = (sweep.ROOT / 'results/water100-paper-T-20261227/angle11/analysis'
            / 'water100_11x11_T_comparison_metrics.json')


def load(path):
    return np.genfromtxt(path, delimiter=',', names=True)


def pct_of_peak(curve):
    return 100 * np.maximum(curve, 0) / curve.max()


def errors(delta):
    return {'mae': float(np.mean(abs(delta))),
            'rmse': float(np.sqrt(np.mean(delta**2)))}


def main():
    sweep.configure()
    sweep.run_references((BEAM,))
    refs = [sweep.REFERENCE_DIR / KEY / str(seed) for seed in sweep.REF_SEEDS[BEAM]]
    what2 = f'{-sweep.momentum_fwhm_for_one_mev(BEAM):.7f}'
    for path in refs:
        beam, = [s for s in (path / 'lineage.inp').read_text().splitlines() if s.startswith('BEAM ')]
        assert float(beam[10:20]) == -BEAM / 1000 and beam[20:30].strip() == what2

    manifest = json.loads((GPU / 'run_manifest.json').read_text())
    cmd = manifest['command']
    assert float(cmd[cmd.index('--sigma-e') + 1]) == 1
    assert '--eq15-straggling' in cmd and '--straggling-table' not in cmd
    assert manifest['primary_elastic_jump'] is False
    g, s = (load(GPU / name) for name in ('dose_components_audit.csv', 'secondary_score_partition.csv'))
    x = sweep.X
    for d in (g, s):
        np.testing.assert_allclose(d['depth_cm'] - .01, x, rtol=0, atol=2e-11)
    gp = g['primary_continuous']
    gt = gp + s['secondary_continuous']
    fp, ft = sweep.fluka_curves(BEAM)

    fig, ax = plt.subplots(2, 2, figsize=(11.69, 8.27), layout='constrained')
    fig.suptitle('Water 100 MeV | corrected FLUKA, 1 MeV beam energy spread'
                 '\nGPU: 700 energy groups, 11×11, paper T(E), no jump, shared Water330 inputs')
    original = json.loads(PREVIOUS.read_text())['metrics']
    result = {'FLUKA_WHAT2_GeV_per_c': float(what2), 'beam_energy_sigma_MeV': 1,
              'FLUKA_references': [str(p) for p in refs],
              'FLUKA_histories': len(refs) * sweep.HISTORIES,
              'GPU_manifest': str(GPU / 'run_manifest.json'), 'metrics': {}}
    for axes, key, title, gpu, ref in (
            (ax[0], 'primary', 'Primary', gp, fp),
            (ax[1], 'matched_protons', 'Total: primary + matched 101 protons', gt, ft)):
        norm_err = errors(pct_of_peak(gpu) - pct_of_peak(ref))
        result['metrics'][key] = {
            'absolute_MeV_per_cm': errors(gpu - ref),
            'own_peak_normalized_percentage_points': norm_err,
            'GPU_peak_MeV_per_cm': float(gpu.max()), 'FLUKA_peak_MeV_per_cm': float(ref.max()),
            'GPU_peak_depth_cm': float(x[gpu.argmax()]), 'FLUKA_peak_depth_cm': float(x[ref.argmax()]),
            'peak_bias_percent': float(100 * (gpu.max() / ref.max() - 1)),
            'previous_paper_T': original[key]['Paper Eq. (27) T'],
        }
        for a, v, w, ylabel, caption in (
                (axes[0], gpu, ref, 'MeV/cm per incident proton', 'absolute'),
                (axes[1], pct_of_peak(gpu), pct_of_peak(ref), '% of own peak',
                 f'normalized: MAE {norm_err["mae"]:.3f}, RMSE {norm_err["rmse"]:.3f} pp')):
            a.plot(x, w, 'k--', label='FLUKA (corrected)')
            a.plot(x, v, color='#187ca6', label='GPU')
            a.set(title=f'{title} · {caption}', xlabel='Depth (cm)', ylabel=ylabel, xlim=(0, 40))
            a.grid(alpha=.25)
            a.legend()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'water100_corrected_idd.pdf')
    plt.close(fig)
    np.savetxt(OUT / 'water100_corrected_idd.csv', np.column_stack([x, gp, fp, gt, ft]),
               delimiter=',', comments='', header='depth_cm,GPU_primary,FLUKA_primary,GPU_total,FLUKA_total')
    text = json.dumps(result, indent=2) + '\n'
    (OUT / 'water100_corrected_metrics.json').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
