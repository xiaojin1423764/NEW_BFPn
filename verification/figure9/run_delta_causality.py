"""Controlled water230 diagnostics; retain the discrete incident delta.

The no-transverse-transport runs use a separable 2x2 transverse mesh. They are
diagnostics, not replacements for the fixed production configuration.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'delta_causality'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--angles', type=int, nargs='+', default=[11, 21])
parser.add_argument('--variant', choices=['integrated', 'no_angle', 'smooth', 'smooth01'], default='integrated')
parser.add_argument('--lu', type=float, default=2.0)
args = parser.parse_args()
for angle in args.angles:
    baseline = ROOT / 'eq112_113_weak_reference_secondary' / (
        'uv_four_case' if angle == 11 else 'uv_four_case_angle21') / 'water230'
    manifest = json.loads((baseline / 'run_manifest.json').read_text())
    command = manifest['command'].copy()
    if args.variant in ('smooth', 'smooth01'):
        build = 'build-delta-smooth' if args.variant == 'smooth' else 'build-delta-smooth01'
        command[0] = str(ROOT / build / 'bfp_full_metric_solver')
    binary = Path(command[0])
    folder = OUT / f'{args.variant}_n{angle}_lu{args.lu:g}'
    if folder.exists():
        status_path = folder / 'status.json'
        if status_path.exists() and json.loads(status_path.read_text()).get('complete'):
            print(f'Skip completed {folder.name}', flush=True)
            continue
        raise SystemExit(f'Refusing to overwrite incomplete {folder}')
    folder.mkdir(parents=True)
    for flag, value in [('--nmu', angle), ('--nom', angle), ('--ny', 2), ('--nz', 2),
                        ('--lu', args.lu), ('--lv', args.lu), ('--output-dir', folder)]:
        command[command.index(flag) + 1] = str(value)
    if '--uv-dose-depths' in command:
        index = command.index('--uv-dose-depths')
        del command[index:index+2]
    command += ['--no-transport']
    if args.variant == 'no_angle':
        command += ['--no-angle']
    run_manifest = {
        'command': command,
        'note': 'Homogeneous medium with transverse transport disabled; Ny=Nz=2 is a '
                'separable integration diagnostic. Finite-width variants change only the '
                'incident angular sigma in a temporary source copy.',
        'baseline_manifest': str(baseline / 'run_manifest.json'),
        'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'main_source_sha256': hashlib.sha256((
            Path('/tmp/new-bfpn-delta-smooth-source/src/main.cu') if args.variant == 'smooth'
            else Path('/tmp/new-bfpn-delta-smooth01-source/src/main.cu') if args.variant == 'smooth01'
            else ROOT / 'uv-source/src/main.cu'
        ).read_bytes()).hexdigest(),
        'initial_angular_sigma': 0.3 if args.variant == 'smooth'
                                 else 0.1 if args.variant == 'smooth01' else 1e-6,
        'normalize_initial_mass': True,
    }
    (folder / 'run_manifest.json').write_text(json.dumps(run_manifest, indent=2))
    (folder / 'status.json').write_text(json.dumps({'complete': False, 'state': 'running'}))
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ':'.join(str(p) for p in
        (ROOT / 'venv/lib/python3.12/site-packages/nvidia').glob('*/lib')) + ':' + env.get('LD_LIBRARY_PATH', '')
    env['OMP_NUM_THREADS'] = '4'
    started = time.monotonic()
    print(f'Running {folder.name}', flush=True)
    with (folder / 'run.log').open('w') as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    status = {'complete': result.returncode == 0, 'returncode': result.returncode,
              'seconds': time.monotonic() - started}
    (folder / 'status.json').write_text(json.dumps(status, indent=2))
    if result.returncode:
        raise SystemExit(f'Run failed: {folder}; exit code {result.returncode}')
    print(f'Completed {folder.name}: {status["seconds"]:.1f}s', flush=True)
