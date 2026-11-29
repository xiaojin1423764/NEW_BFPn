"""Run isolated true-residual instrumentation against the water230 baseline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'pcg_residual_audit'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mode', choices=('reduced', 'full'), required=True)
parser.add_argument('--angle', type=int, choices=(11, 21), required=True)
parser.add_argument('--tag', default='')
parser.add_argument('--no-breakdown-floor', action='store_true')
args = parser.parse_args()
BINARY = ROOT / ('build-pcg-no-floor' if args.no_breakdown_floor else
                 'build-pcg-audit') / 'bfp_full_metric_solver'

if args.mode == 'reduced':
    original = ROOT / 'delta_causality' / f'integrated_n{args.angle}_lu2'
else:
    original = ROOT / 'eq112_113_weak_reference_secondary' / (
        'uv_four_case' if args.angle == 11 else 'uv_four_case_angle21') / 'water230'
base = json.loads((original / 'run_manifest.json').read_text())
command = base['command'].copy()
folder = OUT / f'{args.mode}_n{args.angle}{"_" + args.tag if args.tag else ""}'
if folder.exists():
    raise SystemExit(f'Refusing to overwrite {folder}')
folder.mkdir(parents=True)
command[0] = str(BINARY)
command[command.index('--output-dir') + 1] = str(folder)
if '--uv-dose-depths' in command:
    i = command.index('--uv-dose-depths')
    del command[i:i+2]
if args.mode == 'full':
    # Preserve the baseline dx=dt=0.02 cm and include the 32.4 cm peak.
    command[1] = '1630'
    command[command.index('--time') + 1] = '32.6'
    command[command.index('--lx') + 1] = '32.6'
manifest = {
    'command': command,
    'original_run': str(original),
    'binary_sha256': hashlib.sha256(BINARY.read_bytes()).hexdigest(),
    'instrumented_source': '/tmp/new-bfpn-pcg-no-floor-source' if args.no_breakdown_floor
                           else '/tmp/new-bfpn-pcg-audit-source',
    'angle_source_sha256': hashlib.sha256((Path('/tmp/new-bfpn-pcg-no-floor-source'
                                                 if args.no_breakdown_floor else
                                                 '/tmp/new-bfpn-pcg-audit-source') /
                                           'src/angle_diffusion.cu').read_bytes()).hexdigest(),
    'significant_rhs_norm_threshold': 1e-7,
    'true_relative_residual_threshold': 1e-9,
    'note': ('PCG residual counters added; absolute denominator floor set to zero. '
             if args.no_breakdown_floor else 'Only PCG residual counters added; '
             'state update unchanged. ') +
            'Physical inputs unchanged. Full mode stops after the Bragg peak '
            'while preserving dx=dt=0.02 cm.',
}
(folder / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
(folder / 'status.json').write_text(json.dumps({'complete': False, 'state': 'running'}))
env = os.environ.copy()
env['LD_LIBRARY_PATH'] = ':'.join(str(p) for p in
    (ROOT / 'venv/lib/python3.12/site-packages/nvidia').glob('*/lib')) + ':' + env.get('LD_LIBRARY_PATH', '')
env['OMP_NUM_THREADS'] = '4'
started = time.monotonic()
with (folder / 'run.log').open('w') as log:
    result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
status = {'complete': result.returncode == 0, 'returncode': result.returncode,
          'seconds': time.monotonic() - started}
if result.returncode == 0:
    original_idd = np.loadtxt(original / 'idd_total_output.txt')
    observed_idd = np.loadtxt(folder / 'idd_total_output.txt')
    assert np.array_equal(original_idd[:len(observed_idd), 0], observed_idd[:, 0])
    status['baseline_idd_max_abs_difference'] = float(np.max(
        np.abs(original_idd[:len(observed_idd), 1] - observed_idd[:, 1])))
(folder / 'status.json').write_text(json.dumps(status, indent=2))
print(folder, status, flush=True)
if result.returncode:
    raise SystemExit(result.returncode)
