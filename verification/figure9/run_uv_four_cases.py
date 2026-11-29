"""Run four Eq. (112)+(113) cases with five full-memory UV dose snapshots each."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parents[2] / 'BFPn_GPU'
BASE = ROOT / 'controlled_audit/weak_reference_secondary/water230/run_manifest.json'
OUT = ROOT / 'eq112_113_weak_reference_secondary/uv_four_case'
CASES = {
    'water100': (10, [6.72, 7.22, 7.52, 7.72, 8.12]),
    'water230': (40, [31.60, 32.10, 32.40, 32.60, 33.00]),
    'bone100': (10, [4.00, 4.50, 4.80, 5.00, 5.40]),
    'bone230': (40, [19.80, 20.30, 20.60, 20.80, 21.20]),
}
SOURCE = {
    'water': REFERENCE / 'results/fluka_sigma_refit'
             / 'water_230_a4_protons_eventid_fit_20260903/secondary_source',
    'bone': REFERENCE / 'results/fluka_sigma_refit'
            / 'bone_230_a4_allprotons_event_ledger_20260903'
            / 'fitted_sigma_only_mass_cs/secondary_source',
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case', choices=CASES)
parser.add_argument('--angle', type=int, choices=(11, 21), default=11)
parser.add_argument('--skip-completed', action='store_true')
args = parser.parse_args()

if args.angle != 11:
    OUT = OUT.with_name(f'uv_four_case_angle{args.angle}')

base = json.loads(BASE.read_text())
binary = ROOT / ('build-uv21' if args.angle == 21 else 'build-uv') / 'bfp_full_metric_solver'
env = os.environ.copy()
env['LD_LIBRARY_PATH'] = ':'.join(str(p) for p in
    (ROOT / 'venv/lib/python3.12/site-packages/nvidia').glob('*/lib')) + ':' + env.get('LD_LIBRARY_PATH', '')
env['OMP_NUM_THREADS'] = '4'

for case in ([args.case] if args.case else CASES):
    material = 'water' if case.startswith('water') else 'bone'
    energy = int(case[-3:])
    extent, depths = CASES[case]
    folder = OUT / case
    if folder.exists():
        status_file = folder / 'status.json'
        if args.skip_completed and status_file.exists() and json.loads(status_file.read_text()).get('complete'):
            print(f'Skipping completed {case}', flush=True)
            continue
        raise SystemExit(f'Refusing to overwrite {folder}')
    folder.mkdir(parents=True)
    command = base['command'].copy()
    command[0] = str(binary)
    for key, value in [('--time', extent), ('--lx', extent), ('--energy', energy),
                       ('--material', material), ('--data', REFERENCE / 'BFPn_CPU_Solver' / material),
                       ('--output-dir', folder),
                       ('--secondary-data', SOURCE[material])]:
        command[command.index(key) + 1] = str(value)
    for key in ('--nmu', '--nom'):
        command[command.index(key) + 1] = str(args.angle)
    command += ['--uv-dose-depths', ','.join(str(v) for v in depths)]
    inputs = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for root in [REFERENCE / 'BFPn_CPU_Solver' / material, SOURCE[material]]
        for p in root.glob('*.txt')
    }
    generated = ROOT / 'uv-source'
    source_hashes = {
        str(p.relative_to(generated)): hashlib.sha256(p.read_bytes()).hexdigest()
        for part in ['src', 'include'] for p in (generated / part).glob('*') if p.is_file()
    }
    manifest = {
        'case': case, 'command': command, 'grid': {'nx': 2000, 'ny': 14, 'nz': 14,
            'ng': 500, 'nmu': args.angle, 'nom': args.angle},
        'x_domain_cm': extent, 'uv_requested_depths_cm': depths,
        'physics': 'Baseline weak source projection; S=T=1; material Eq.112+113 score.',
        'source_table_note': 'Published 230 MeV independent source table reused at 100 MeV; no new fit.',
        'inputs_sha256': inputs, 'source_sha256': source_hashes,
        'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
    }
    (folder / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    (folder / 'status.json').write_text(json.dumps({'complete': False, 'state': 'running'}))
    start = time.monotonic()
    print(f'Running {case}: depths={depths}', flush=True)
    with (folder / 'run.log').open('w') as log:
        try:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            (folder / 'status.json').write_text(json.dumps(
                {'complete': False, 'state': 'failed', 'returncode': exc.returncode}))
            raise
    primary = np.loadtxt(folder / 'idd_output.txt')
    total = np.loadtxt(folder / 'idd_total_output.txt')
    planes = sorted(folder.glob('uv_dose_req*.csv'))
    assert len(primary) == len(total) == 2000 and len(planes) == 5
    assert np.isfinite(primary).all() and np.isfinite(total).all()
    if case == 'water230':
        original = np.loadtxt(ROOT / 'controlled_audit/weak_reference_secondary/water230/idd_total_output.txt')
        assert np.allclose(total, original, rtol=0, atol=1e-12)
    result = {'complete': True, 'seconds': time.monotonic()-start,
              'peak_depth_cm': float(total[np.argmax(total[:, 1]), 0]),
              'peak_raw_total': float(total[:, 1].max()),
              'uv_planes': [p.name for p in planes],
              'total_sha256': hashlib.sha256((folder / 'idd_total_output.txt').read_bytes()).hexdigest()}
    (folder / 'status.json').write_text(json.dumps(result, indent=2))
    print(f'Completed {case}: peak={result["peak_depth_cm"]:.3f} cm, '
          f'{result["seconds"]:.1f} s', flush=True)
