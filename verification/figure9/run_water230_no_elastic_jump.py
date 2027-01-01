#!/usr/bin/env python3
"""Replay Water230 cuboid baseline with only primary elastic jump disabled."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'results/water230-primary-sigma101-20261216'
OUT = ROOT / 'results/water230-no-elastic-jump-20261227'


def replay(angle):
    source = ARCHIVE / f'angle{angle}/full/run_manifest.json'
    manifest = json.loads(source.read_text())
    out = OUT / f'angle{angle}/full'
    out.mkdir(parents=True, exist_ok=False)
    command = manifest['command'][:]
    command[command.index('--output-dir') + 1] = str(out)
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    env.update({k: v for k, v in manifest['environment'].items()
                if k != 'BFPN_PRIMARY_ELASTIC_JUMP'})
    replay_manifest = {
        'source_run_manifest': str(source),
        'source_run_manifest_sha256': __import__('hashlib').sha256(source.read_bytes()).hexdigest(),
        'command': command,
        'environment': manifest['environment'] | {'BFPN_PRIMARY_ELASTIC_JUMP': None},
        'single_change': 'BFPN_PRIMARY_ELASTIC_JUMP unset; all archived Water230 cuboid inputs retained',
    }
    (out / 'run_manifest.json').write_text(json.dumps(replay_manifest, indent=2) + '\n')
    print(f'START {angle}x{angle}: {out}', flush=True)
    with (out / 'run.log').open('w') as log:
        proc = subprocess.Popen(['stdbuf', '-oL', *command], cwd=out, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
        last = time.monotonic()
        while proc.poll() is None:
            time.sleep(5)
            if time.monotonic() - last >= 60:
                log.flush()
                lines = (out / 'run.log').read_text(errors='replace').splitlines()
                tail = '\n'.join(lines[-3:])
                print(f'RUNNING {angle}x{angle} ({int(time.monotonic()-last)}s since heartbeat)\n{tail}', flush=True)
                last = time.monotonic()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
    status_path = out / 'status.json'
    status = json.loads(status_path.read_text())
    if not status.get('complete') or status.get('steps') != 2000:
        raise RuntimeError(f'Incomplete {angle} run: {status}')
    print(f'DONE {angle}x{angle}: {status.get("seconds")} s', flush=True)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for n in (11,):
        replay(n)
