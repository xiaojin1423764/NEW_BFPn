"""Freeze or verify the selected bone full-transport baseline."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LOCK = ROOT / 'bone_baseline.lock.json'
RUNS = {
    'bone100_angle11': (100, 10, ROOT / 'eq112_113_weak_reference_secondary/centered_fd_bone100/angle11/fluka_S'),
    'bone230_angle11': (230, 40, ROOT / 'eq112_113_weak_reference_secondary/centered_fd_bone230/fluka_stopping/angle11/full'),
}
RUN_FILES = ('run_manifest.json', 'status.json', 'dose_components_audit.csv',
             'idd_output.txt', 'idd_total_output.txt', 'stopping_faces_audit.csv')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def flag(command, name):
    return command[command.index(name) + 1]


def checked_run(energy, length, folder):
    manifest = json.loads((folder / 'run_manifest.json').read_text())
    status = json.loads((folder / 'status.json').read_text())
    command = manifest['command']
    expected = {'--material': 'bone', '--nmu': '11', '--nom': '11',
                '--ng': '500', '--energy': str(energy), '--time': str(length)}
    if command[1] != '2000' or any(flag(command, key) != value for key, value in expected.items()):
        raise ValueError(f'Grid or beam changed: {folder}')
    if Path(flag(command, '--output-dir')).resolve() != folder.resolve():
        raise ValueError(f'Output directory changed: {folder}')
    if not status.get('complete') or status.get('finite_dose_audit_rows') != 2000:
        raise ValueError(f'Incomplete run: {folder}')
    table = Path(flag(command, '--stopping-table'))
    if sha256(table) != manifest['stopping_table_sha256']:
        raise ValueError(f'Stopping table changed: {folder}')
    binary = Path(command[0])
    operator = Path(manifest['operator'])
    if sha256(binary) != manifest['binary_sha256'] or sha256(operator) != manifest['operator_sha256']:
        raise ValueError(f'Binary or angular operator changed: {folder}')
    for option, keys in (('--data', ('primary_data_sha256', 'data_sha256')),
                         ('--secondary-data', ('secondary_data_sha256', 'secondary-data_sha256'))):
        recorded = next((manifest[key] for key in keys if key in manifest), None)
        if recorded is None:
            raise ValueError(f'Missing input hashes for {option}: {folder}')
        input_dir = Path(flag(command, option))
        if any(sha256(input_dir / name) != expected for name, expected in recorded.items()):
            raise ValueError(f'Input data changed for {option}: {folder}')
    with (folder / 'dose_components_audit.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2000 or not all(math.isfinite(float(value))
                                     for row in rows for value in row.values()):
        raise ValueError(f'Dose audit invalid: {folder}')
    if not math.isclose(float(rows[-1]['depth_cm']), length, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f'Run did not reach {length} cm: {folder}')
    with (folder / 'stopping_faces_audit.csv').open(newline='') as stream:
        faces = list(csv.DictReader(stream))
    if len(faces) != 501 or any(not math.isclose(float(row['primary_stopping_MeV_per_cm']),
                                                 float(row['secondary_stopping_MeV_per_cm']),
                                                 rel_tol=0, abs_tol=1e-12) for row in faces):
        raise ValueError(f'Stopping audit invalid: {folder}')
    return {
        'run_dir': str(folder.relative_to(ROOT)),
        'run_files_sha256': {name: sha256(folder / name) for name in RUN_FILES},
        'binary_sha256': sha256(binary),
        'operator_sha256': sha256(operator),
        'stopping_table_sha256': sha256(table),
    }


def snapshot():
    runs = {name: checked_run(energy, length, folder)
            for name, (energy, length, folder) in RUNS.items()}
    if runs['bone100_angle11']['stopping_table_sha256'] != runs['bone230_angle11']['stopping_table_sha256']:
        raise ValueError('Bone runs use different stopping tables')
    base = ROOT / 'eq112_113_weak_reference_secondary'
    results = {
        'bone100_angle11': base / 'centered_fd_bone100',
        'bone230_angle11': base / 'centered_fd_bone230/fluka_stopping',
    }
    result_files = {
        name: {file: sha256(folder / file) for file in
               ('comparison_metrics.csv', 'idd_angle11_normalized.csv', 'idd_angle11_fluka_stopping.pdf')}
        for name, folder in results.items()
    }
    reference_root = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous'
    references = {
        case: {file: sha256(reference_root / case / file)
               for file in ('idd_primary_output.txt', 'idd_secondary_difference.txt')}
        for case in ('bone_100', 'bone_230')
    }
    patches = {name: sha256(ROOT / name) for name in
               ('centered_fd_angle.patch', 'fluka_stopping_table.patch',
                'centered_fd_bone100_dt.patch')}
    return {
        'name': 'bone_centered_fd_fluka_stopping_11x11',
        'purpose': 'Fixed bone100 and bone230 comparison baseline for subsequent bone studies.',
        'runs': runs,
        'comparison_files_sha256': result_files,
        'fluka_reference_files_sha256': references,
        'source_patches_sha256': patches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--create-lock', action='store_true',
                        help='Create the lock once from existing completed runs; never overwrite it')
    args = parser.parse_args()
    current = snapshot()
    if args.create_lock:
        with LOCK.open('x') as stream:
            json.dump(current, stream, indent=2)
            stream.write('\n')
        print(f'Created {LOCK}')
    else:
        locked = json.loads(LOCK.read_text())
        if current != locked:
            raise RuntimeError(f'Bone baseline differs from {LOCK}')
        print('Bone baseline verified: bone100 and bone230, both 11x11 (2000 steps)')


if __name__ == '__main__':
    main()
