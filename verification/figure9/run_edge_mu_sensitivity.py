"""Water230 sensitivity: fill one missing source energy-loss parameter from its neighbor."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / 'controlled_audit/weak_reference_secondary/water230'
OUT = ROOT / 'controlled_audit/weak_edge_mu_neighbor/water230'
DATA = ROOT / 'controlled_audit/weak_edge_mu_neighbor/secondary_source'
if OUT.exists() or DATA.exists():
    raise SystemExit('Refusing to overwrite existing sensitivity run or source table')

previous = json.loads((ORIGINAL / 'run_manifest.json').read_text())
old_data = Path(previous['command'][previous['command'].index('--secondary-data') + 1])
shutil.copytree(old_data, DATA)
table = DATA / 'data_cross.txt'
lines = table.read_text().splitlines(keepends=True)
ng = previous['user_grids']['ng']
missing_group = 443
row = ng - 1 - missing_group
current = lines[row].split()
neighbor = lines[row + 1].split()
assert len(current) == len(neighbor) == 3
assert float(current[2]) == 0 and float(neighbor[2]) > 0
current[2] = neighbor[2]
lines[row] = '\t'.join(current) + '\n'
table.write_text(''.join(lines))

OUT.mkdir(parents=True)
cmd = previous['command'].copy()
cmd[cmd.index('--secondary-data') + 1] = str(DATA)
cmd[cmd.index('--output-dir') + 1] = str(OUT)
manifest = dict(previous)
manifest.update(
    command=cmd,
    variant='weak_edge_mu_neighbor',
    note=('Diagnostic only: one source-table P1 energy-loss parameter at input '
          'group 443 was zero despite positive source sigma. Replace it with '
          'the neighboring group 442 value; all other inputs, physics, grid '
          'and Eq112+Eq113 scoring unchanged. This imputation is not a validated fit.'),
    changed_input={'group': missing_group, 'energy_center_MeV': 1 + (missing_group + .5) * 259/ng,
                   'old_mu_MeV': 0, 'new_mu_MeV': float(neighbor[2]),
                   'file_row_zero_based': row},
    inputs_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in DATA.glob('*.txt')},
)
(OUT / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
env = os.environ.copy()
env['LD_LIBRARY_PATH'] = ':'.join(str(p) for p in
    (ROOT / 'venv/lib/python3.12/site-packages/nvidia').glob('*/lib')) + ':' + env.get('LD_LIBRARY_PATH', '')
env['OMP_NUM_THREADS'] = '4'
start = time.monotonic()
(OUT / 'status.json').write_text(json.dumps({'complete': False, 'state': 'running'}))
with (OUT / 'run.log').open('w') as f:
    try:
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    except subprocess.CalledProcessError as exc:
        (OUT / 'status.json').write_text(json.dumps(
            {'complete': False, 'state': 'failed', 'returncode': exc.returncode}))
        raise
duration = time.monotonic() - start
p = np.loadtxt(OUT / 'idd_output.txt')
baseline = np.loadtxt(ORIGINAL / 'idd_output.txt')
assert len(p) == 2000 and np.array_equal(p, baseline)
(OUT / 'status.json').write_text(json.dumps(
    {'complete': True, 'seconds': duration, 'primary_unchanged': True}, indent=2))
print(f'weak_edge_mu_neighbor complete {duration:.2f}s', flush=True)
