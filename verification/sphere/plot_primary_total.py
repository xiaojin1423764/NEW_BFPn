#!/usr/bin/env python3
"""Separate primary/total sphere comparisons; optionally follow an active run."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fluka_reference import parse_lis

HERE = Path(__file__).resolve().parent
DEFAULT_FLUKA = HERE / 'results/fluka-water100-gaussian-sigma03-20261210'
CHANNELS = (('primary', 'beam_primary', 'Primary', 'Eq.10.8', 'BEAMPART'),
            ('total', 'total', 'Total', 'Eq.10.8 + Eq.10.9', 'all particles'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def save(fig, stem):
    for suffix in ('png', 'pdf'):
        fig.savefig(stem.with_suffix('.' + suffix), dpi=180)
    plt.close(fig)


def generate(solver, fluka, output):
    output.mkdir(parents=True, exist_ok=True)
    job=json.loads((solver/'job_manifest.json').read_text())
    material=job.get('material','water')
    energy=job['energy_MeV']
    display_end=12 if energy<=100 else 30
    references, computed, summaries = {}, {}, {}
    for case in ('radial', 'tilted'):
        folder = fluka / case
        meta = json.loads((folder / 'run_manifest.json').read_text())
        assert meta['status'] == 'complete'
        assert meta['beam']['energy_MeV']==energy
        material_name='PBONE' if material=='bone' else 'PWATER'
        assert f'ASSIGNMAT,{material_name},regTarg' in (folder/'sphere.inp').read_text()
        refs = {}
        for name, channel, *_ in CHANNELS:
            path = folder / f'idd_{channel}.csv'
            assert digest(path) == meta['output_sha256'][path.name]
            values = parse_lis(folder / f'{channel}.lis', meta['geometry']['radius_cm'])
            np.testing.assert_array_equal(values, np.loadtxt(path, delimiter=','))
            assert np.isfinite(values).all() and np.all(values[:, 1] >= 0)
            refs[name] = values
        references[case] = refs
        summary = dict(fluka_histories=meta['total_histories'],
                       fluka_primary_definition='USRBIN DOSE filtered by AUXSCORE BEAMPART',
                       fluka_total_definition='USRBIN DOSE, all particles',
                       fluka_reextracted_and_hash_checked=True,
                       fluka_input_sha256=meta['input_sha256'],
                       fluka_output_sha256={name: digest(folder / f'idd_{channel}.csv')
                                            for name, channel, *_ in CHANNELS},
                       gpu_complete=False)
        manifest = solver / case / 'run_manifest.json'
        if manifest.exists():
            run = json.loads(manifest.read_text())
            if run.get('status') == 'complete':
                assert run['source']['sigma_yz_cm'] == meta['beam']['sigma_yz_cm']
                assert run['geometry']['tilt_deg'] == meta['geometry']['tilt_deg']
                assert run['material']==material
                gpu = {}
                for name, filename in (('primary', 'idd_output.txt'), ('total', 'idd_total_output.txt')):
                    values = np.loadtxt(solver / case / filename, ndmin=2)
                    assert np.isfinite(values).all() and len(values) == int(run['command'][1])
                    gpu[name] = values
                computed[case] = gpu
                summary.update(gpu_complete=True,
                               gpu_primary_definition='Eq.10.8, includes catastrophic removal',
                               gpu_total_definition='Eq.10.8 + Eq.10.9',
                               gpu_output_sha256={name: digest(solver / case / filename)
                                                  for name, filename in (('primary', 'idd_output.txt'),
                                                                         ('total', 'idd_total_output.txt'))})
        summaries[case] = summary

    def panel(ax, case, name, title, equation, particle):
        ref = references[case][name]
        ref_peak = float(ref[:, 1].max())
        ref_percent = 100 * ref[:, 1] / ref_peak
        error = ref_percent * ref[:, 2] / 100
        summaries[case].setdefault('normalization_peaks', {})[name] = {'fluka': ref_peak}
        if case in computed:
            values = computed[case][name]
            gpu_peak = float(values[:, 1].max())
            summaries[case]['normalization_peaks'][name]['gpu'] = gpu_peak
            ax.plot(values[:, 0], 100 * values[:, 1] / gpu_peak, color='#176b9a', lw=1.5,
                    label=f'GPU {title.lower()} ({equation})')
        ax.plot(ref[:, 0], ref_percent, color='#222222', ls='--', lw=1.2,
                label=f'FLUKA {title.lower()} ({particle})')
        ax.fill_between(ref[:, 0], ref_percent-error, ref_percent+error,
                        color='#555555', alpha=.15, label='FLUKA ±1 SE')
        incidence = 'Radial' if case == 'radial' else 'Tilted: 5° above radial'
        status = '' if case in computed else ' | GPU still running'
        ax.set(title=f'{incidence} | {title}{status}', xlim=(0, display_end),
               xlabel='AB depth X + R [cm]', ylabel='Peak-normalized IDD [%]')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)

    subtitle = (f'{material.title()} sphere R=20 cm | {energy:g} MeV | Gaussian σ=0.3 cm\n'
                'Each curve normalized to its own peak (100%); no smoothing or depth shift')
    for case in ('radial', 'tilted'):
        folder = output / case
        folder.mkdir(exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
        for ax, (name, _, title, equation, particle) in zip(axes, CHANNELS):
            panel(ax, case, name, title, equation, particle)
        fig.suptitle(subtitle, fontsize=11)
        save(fig, folder / 'primary_total')
        for name, _, title, equation, particle in CHANNELS:
            fig, ax = plt.subplots(figsize=(7, 4.8), layout='constrained')
            panel(ax, case, name, title, equation, particle)
            fig.suptitle(subtitle, fontsize=10)
            save(fig, folder / name)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    for row, case in enumerate(('radial', 'tilted')):
        for col, (name, _, title, equation, particle) in enumerate(CHANNELS):
            panel(axes[row, col], case, name, title, equation, particle)
    fig.suptitle(subtitle, fontsize=12)
    save(fig, output / 'primary_total_comparison')
    complete = len(computed) == 2
    result = dict(status='complete' if complete else 'waiting_for_gpu',
                  updated_utc=datetime.now(timezone.utc).isoformat(),
                  solver=str(solver), fluka=str(fluka), cases=summaries,
                  normalization='Each GPU/FLUKA primary/total curve divided by its own native peak; percent; signed values retained',
                  note='Only primary and total are plotted. FLUKA primary is BEAMPART; '
                       'the GPU material-removal functional and FLUKA local dose are distinct tallies.')
    write(output / 'plot_manifest.json', result)
    (output / 'README.md').write_text(
        '# 球域 Primary / Total 独立对照\n\n'
        '每种入射分别绘制 Primary 和 Total，不单独绘制 Secondary。\n'
        'GPU Primary 保持 Eq.10.8（包含灾变移除），Total 为 Eq.10.8+10.9。\n'
        'FLUKA Primary 使用已完成模拟的 AUXSCORE BEAMPART；Total 为全粒子 DOSE。\n'
        '两组均为 4×50,000 条历史，原始 USRBIN 统计重新提取并与归档 CSV 哈希核对。\n'
        '每条 GPU/FLUKA 的 Primary/Total 曲线分别除以自身原生峰值，峰值为100%；保留有符号值。\n'
        '阴影为按同一峰值缩放的 FLUKA ±1 个标准误（未传播峰值估计的不确定度）；不平滑、不平移深度。\n'
        '两种程序的剂量泛函仍有区别，不能由曲线标签理解为定义完全相同。\n\n'
        f'状态：{"两组 GPU 已完成" if complete else "倾斜 GPU 完成后自动补齐"}。\n\n'
        '- [径向 Primary / Total](radial/primary_total.png)\n'
        '- [倾斜 Primary / Total](tilted/primary_total.png)\n'
        '- [两组总图](primary_total_comparison.pdf)\n')
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver', type=Path, required=True)
    parser.add_argument('--fluka', type=Path, default=DEFAULT_FLUKA)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    solver, fluka, output = args.solver.resolve(), args.fluka.resolve(), args.output.resolve()
    signature = None
    while True:
        states = []
        for case in ('radial', 'tilted'):
            path = solver / case / 'run_manifest.json'
            states.append(json.loads(path.read_text()).get('status') if path.exists() else None)
        if tuple(states) != signature:
            complete = generate(solver, fluka, output)
            signature = tuple(states)
            print(f'{datetime.now(timezone.utc).isoformat()} plots updated: {states}', flush=True)
            if complete or not args.watch:
                return
        if args.watch:
            manifest = solver / 'job_manifest.json'
            state = json.loads(manifest.read_text())
            if state.get('status') == 'failed':
                raise RuntimeError('GPU run failed: ' + state.get('error', 'unknown'))
            pid = state.get('pid')
            if pid:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    raise RuntimeError('GPU driver exited before plots could be completed')
            time.sleep(15)


if __name__ == '__main__':
    main()
