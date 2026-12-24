#!/usr/bin/env python3
"""Run one complete sphere case and automatically save a FLUKA comparison.

Suitable for a detached long-running job.  job_manifest.json records the
driver state; the solver's run_manifest.json retains all numerical inputs.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from run_sphere import DEFAULT_BINARY

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def summarize(folder, reference):
    manifest = json.loads((folder/'run_manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Cannot report an incomplete solver run')
    for line in re.findall(r'PCG_AUDIT id=.*', (folder/'run.log').read_text()):
        for field in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'):
            if not re.search(field+r'=0(?: |$)', line):
                raise ValueError('PCG audit failed: '+line)
    bfp = np.loadtxt(folder/'idd_total_output.txt')
    fluka = np.loadtxt(reference/'idd_total.csv', delimiter=',')
    if not np.isfinite(bfp).all():
        raise ValueError('Non-finite dose output')
    cmd = manifest['command']
    value = lambda flag: cmd[cmd.index(flag)+1]
    sigma_yz=float(value('--sigma-yz'))
    same_spatial_source=sigma_yz<=1e-5
    source_note='' if same_spatial_source else f'BFP Gaussian sigma={sigma_yz:g} cm; FLUKA point source (different sources)'
    grid = f"Nx={cmd[1]}, Ny={value('--ny')}, Nz={value('--nz')}, Ng={value('--ng')}, angles={value('--nmu')}x{value('--nom')}"
    x, y = fluka[:, 0], fluka[:, 1]
    predicted = np.interp(x, bfp[:, 0], bfp[:, 1])
    error = 100*(predicted/bfp[:, 1].max()-y/y.max())
    bpeak, fpeak = int(bfp[:, 1].argmax()), int(y.argmax())
    result = dict(grid=grid, same_spatial_source=same_spatial_source, source_note=source_note,
        bfp_peak_cm=float(bfp[bpeak, 0]),
        bfp_peak=float(bfp[bpeak, 1]), fluka_peak_cm=float(x[fpeak]),
        fluka_peak=float(y[fpeak]), peak_shift_mm=float(10*(bfp[bpeak, 0]-x[fpeak])),
        bfp_minimum=float(bfp[:, 1].min()),
        bfp_integral=float(bfp[:, 1].sum()*np.median(np.diff(bfp[:, 0]))),
        fluka_integral=float(y.sum()*np.median(np.diff(x))),
        convention='Raw signed Eq112+113 compared with FLUKA all-particle dose; independently peak-normalized shape errors in percentage points.')
    for name, mask in [('0_10_cm', (x >= 0) & (x <= 10)), ('0_40_cm', (x >= 0) & (x <= 40))]:
        result[name] = dict(MAE_pp=float(np.abs(error[mask]).mean()),
                            RMSE_pp=float(np.sqrt(np.mean(error[mask]**2))))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    axes[0].plot(bfp[:, 0], bfp[:, 1], label='BFP primary + secondary')
    axes[0].plot(x, y, 'k--', label='FLUKA all particles')
    axes[0].set(xlim=(0, 12), ylabel='IDD [MeV cm²/g/incident proton]', title='Absolute score')
    axes[1].plot(bfp[:, 0], bfp[:, 1]/bfp[:, 1].max(), label='BFP')
    axes[1].plot(x, y/y.max(), 'k--', label='FLUKA all particles')
    axes[1].set(xlim=(6.5, 9.5), ylabel='Independently peak-normalized IDD', title='Peak shape')
    for ax in axes:
        ax.set_xlabel('AB depth [cm]')
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle(f"Water 100 MeV, R=20 cm, {folder.name}\n{grid}\n{source_note}")
    for suffix in ('pdf', 'png'):
        fig.savefig(folder/f'sphere_vs_fluka.{suffix}', dpi=180)
    plt.close(fig)
    (folder/'comparison_metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--incidence', choices=('radial', 'tilted'), default='radial')
    p.add_argument('--nx', type=int, default=4000)
    p.add_argument('--ny', type=int, default=24)
    p.add_argument('--nz', type=int, default=24)
    p.add_argument('--ly', type=float, default=8)
    p.add_argument('--lz', type=float, default=8)
    p.add_argument('--sigma-yz', type=float, default=0.3)
    p.add_argument('--point-source', action='store_true')
    p.add_argument('--ng', type=int, default=1000)
    p.add_argument('--angles', type=int, default=13)
    p.add_argument('--binary', type=Path, default=DEFAULT_BINARY)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_file = out/'job_manifest.json'
    if state_file.exists():
        raise FileExistsError('Use a new output directory: '+str(out))
    cmd = [sys.executable, str(HERE/'run_sphere.py'), '--output', str(out),
           '--incidence', args.incidence, '--energy', '100', '--radius', '20',
           '--nx', str(args.nx), '--ny', str(args.ny), '--nz', str(args.nz),
           '--ly', str(args.ly), '--lz', str(args.lz),
           '--sigma-yz', str(args.sigma_yz),
           '--ng', str(args.ng), '--angles', str(args.angles), '--preview',
           '--binary', str(args.binary.resolve())]
    if args.point_source:
        cmd.append('--point-source')
    state = dict(status='running', pid=os.getpid(), started_at_utc=now(), command=cmd,
                 note='One full primary+secondary case, unchanged material coefficients; automatic comparison follows solver completion.')
    state_file.write_text(json.dumps(state, indent=2)+'\n')
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
        result = summarize(out/args.incidence, HERE/'results/fluka-water100'/args.incidence)
        state.update(status='complete', finished_at_utc=now(), result=result,
                     figure=str(out/args.incidence/'sphere_vs_fluka.pdf'))
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        state.update(status='failed', finished_at_utc=now(), error=repr(exc))
        raise
    finally:
        state_file.write_text(json.dumps(state, indent=2)+'\n')


if __name__ == '__main__':
    main()
