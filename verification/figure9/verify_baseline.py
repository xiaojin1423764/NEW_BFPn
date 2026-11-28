"""Verify the fixed water230 Eq. (112)+(113) baseline and its provenance."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / 'eq112_113_weak_reference_secondary'
lock = json.loads((BASELINE / 'baseline.lock.json').read_text())
run = ROOT / lock['source_run']
manifest = json.loads((run / 'run_manifest.json').read_text())
validation = json.loads((BASELINE / 'validation.json').read_text())


def verify_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f'Baseline hash mismatch: {path} ({actual} != {expected})')


for name, expected in lock['artifacts_sha256'].items():
    verify_hash(BASELINE / name, expected)
for name, expected in lock['run_sha256'].items():
    verify_hash(run / name, expected)
verify_hash(Path(manifest['command'][0]), lock['binary_sha256'])
for name, expected in validation['inputs_sha256'].items():
    verify_hash(Path(name), expected)

if manifest['user_grids'] != lock['grid'] or validation['grid'] != lock['grid']:
    raise RuntimeError('Baseline grid differs from locked grid')
if Path(validation['source_run']).resolve() != run.resolve():
    raise RuntimeError('Baseline validation points to another source run')

dose = np.genfromtxt(BASELINE / 'dose_eq112_113.csv', delimiter=',', names=True)
if len(dose) != lock['grid']['nx'] or not all(np.isfinite(dose[k]).all() for k in dose.dtype.names):
    raise RuntimeError('Baseline dose is incomplete or nonfinite')
if not np.allclose(dose['primary_eq112_raw'] + dose['secondary_eq113_raw'],
                   dose['total_raw'], rtol=0, atol=1e-12):
    raise RuntimeError('Baseline total differs from raw Eq. (112)+(113) sum')

print(f"Baseline verified: {lock['name']} ({len(dose)} depth rows)")
print(f"PDF SHA-256: {lock['artifacts_sha256']['comparison.pdf']}")
