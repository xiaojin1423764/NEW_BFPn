"""Validate and finalize a solver run whose launcher was stopped."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('case', choices=('water100', 'water230', 'bone100', 'bone230'))
parser.add_argument('--angle', type=int, default=21)
args = parser.parse_args()
folder = root / 'eq112_113_weak_reference_secondary' / f'uv_four_case_angle{args.angle}' / args.case
manifest = json.loads((folder / 'run_manifest.json').read_text())
assert manifest['grid'] == {'nx': 2000, 'ny': 14, 'nz': 14, 'ng': 500,
                            'nmu': args.angle, 'nom': args.angle}
assert hashlib.sha256(Path(manifest['command'][0]).read_bytes()).hexdigest() == manifest['binary_sha256']
log = (folder / 'run.log').read_text()
assert 'Step 2000,' in log and 'Solver completed.' in log
primary = np.loadtxt(folder / 'idd_output.txt')
total = np.loadtxt(folder / 'idd_total_output.txt')
assert primary.shape == total.shape == (2000, 2)
assert np.isfinite(primary).all() and np.isfinite(total).all()
planes = sorted(folder.glob('uv_dose_req*.csv'))
assert len(planes) == 5
for plane in planes:
    data = np.genfromtxt(plane, delimiter=',', names=True)
    assert len(data) == args.angle**2
    assert all(np.isfinite(data[name]).all() for name in data.dtype.names)
seconds = float(re.search(r'^  total\s+([0-9.]+) s,', log, re.M).group(1))
result = {'complete': True, 'seconds': seconds,
          'peak_depth_cm': float(total[np.argmax(total[:, 1]), 0]),
          'peak_raw_total': float(total[:, 1].max()),
          'uv_planes': [p.name for p in planes],
          'total_sha256': hashlib.sha256((folder / 'idd_total_output.txt').read_bytes()).hexdigest()}
(folder / 'status.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
