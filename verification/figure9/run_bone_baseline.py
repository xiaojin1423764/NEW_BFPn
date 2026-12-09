"""Replay the locked bone calculation path into a new output directory."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import time

from verify_bone_baseline import LOCK, ROOT, RUNS, sha256, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('bone100', 'bone230'))
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Print the locked command without running it')
    args = parser.parse_args()

    if snapshot() != json.loads(LOCK.read_text()):
        raise RuntimeError('Bone baseline verification failed')
    key = f'{args.case}_angle11'
    energy, length, baseline = RUNS[key]
    old = json.loads((baseline / 'run_manifest.json').read_text())
    command = list(old['command'])
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f'Output directory already exists: {output}')
    command[command.index('--output-dir') + 1] = str(output)
    environment = os.environ.copy()
    environment['BFPN_CENTERED_FD_ANGLE_FILE'] = old['operator']
    environment['OPENBLAS_NUM_THREADS'] = '1'
    if args.dry_run:
        print(json.dumps({'command': command, 'angle_operator': old['operator'],
                          'baseline_lock_sha256': sha256(LOCK)}, indent=2))
        return

    output.mkdir(parents=True)
    started = time.time()
    (output / 'run_manifest.json').write_text(json.dumps({
        'case': args.case, 'baseline': key, 'command': command,
        'angle_operator': old['operator'], 'angle_operator_sha256': old['operator_sha256'],
        'baseline_run_manifest': str(baseline / 'run_manifest.json'),
        'baseline_run_manifest_sha256': sha256(baseline / 'run_manifest.json'),
        'baseline_lock_sha256': sha256(LOCK), 'binary_sha256': sha256(command[0]),
        'stopping_table_sha256': old['stopping_table_sha256'],
        'started_unix': started,
    }, indent=2))
    status = output / 'status.json'
    status.write_text(json.dumps({'complete': False, 'started_unix': started}, indent=2))
    with (output / 'run.log').open('w') as log:
        result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        status.write_text(json.dumps({'complete': False, 'returncode': result.returncode}, indent=2))
        raise RuntimeError(f'Solver failed; see {output / "run.log"}')
    with (output / 'dose_components_audit.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2000 or not all(math.isfinite(float(value)) for row in rows for value in row.values()):
        raise RuntimeError(f'Incomplete or nonfinite dose audit: {output}')
    if not math.isclose(float(rows[-1]['depth_cm']), length, rel_tol=0, abs_tol=1e-10):
        raise RuntimeError(f'Run did not reach {length} cm: {output}')
    with (output / 'stopping_faces_audit.csv').open(newline='') as stream:
        faces = list(csv.DictReader(stream))
    if len(faces) != 501 or any(not math.isclose(float(row['primary_stopping_MeV_per_cm']),
                                                 float(row['secondary_stopping_MeV_per_cm']),
                                                 rel_tol=0, abs_tol=1e-12) for row in faces):
        raise RuntimeError(f'Stopping audit invalid: {output}')
    status.write_text(json.dumps({'complete': True, 'finite_dose_audit_rows': len(rows),
                                  'seconds': time.time() - started, 'energy_MeV': energy}, indent=2))
    print(f'Completed {args.case} 11x11: {output}')


if __name__ == '__main__':
    main()
