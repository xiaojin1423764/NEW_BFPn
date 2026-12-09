"""Isolate bone230 energy-grid and depth-step effects on the primary range."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'eq112_113_weak_reference_secondary/centered_fd_bone230/angle11/full'
OUT = ROOT / 'range_shift_diagnostic'


def main():
    baseline = json.loads((BASE / 'run_manifest.json').read_text())
    environment = os.environ.copy()
    libraries = list((ROOT / 'venv/lib').glob('python*/site-packages/nvidia/*/lib'))
    environment['LD_LIBRARY_PATH'] = ':'.join(map(str, libraries)) + ':' + environment.get('LD_LIBRARY_PATH', '')
    for ng, nx in ((500, 2000), (1000, 2000), (2000, 2000), (2000, 4000)):
        folder = OUT / f'bone230_energy_only_ng{ng}_nx{nx}'
        folder.mkdir(parents=True, exist_ok=True)
        command = baseline['command'].copy()
        command[0] = str(ROOT / 'build-uv/bfp_full_metric_solver')
        command[1] = str(nx)
        for flag, value in (('--ny', 2), ('--nz', 2), ('--ng', ng), ('--output-dir', folder)):
            command[command.index(flag) + 1] = str(value)
        command += ['--energy-only', '--no-transport', '--no-angle', '--primary-only']
        manifest = {
            'command': command,
            'binary_sha256': hashlib.sha256(Path(command[0]).read_bytes()).hexdigest(),
            'baseline_manifest': str(BASE / 'run_manifest.json'),
            'scope': 'Energy subsystem diagnostic; delta incidence, no angular or lateral evolution, no secondary.',
        }
        (folder / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        started = time.monotonic()
        with (folder / 'run.log').open('w') as log:
            result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        status = {'complete': result.returncode == 0, 'returncode': result.returncode,
                  'seconds': time.monotonic() - started}
        (folder / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
        print(folder.name, status, flush=True)
        result.check_returncode()


if __name__ == '__main__':
    main()
