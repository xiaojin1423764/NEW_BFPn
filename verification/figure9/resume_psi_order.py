"""Resume the suspended bone230 41x41 solver, checking process identity."""

import argparse
import json
import os
from pathlib import Path
import signal
import time

from verify_bone_baseline import sha256


ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'psi_angle_order/bone230_fluka_S/n41_ny8_steps2000'


def identity(pid):
    proc = Path('/proc') / str(pid)
    stat = (proc / 'stat').read_text()
    fields = stat[stat.rfind(')') + 2:].split()
    return fields[0], fields[19], (proc / 'cmdline').read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check the paused process without resuming')
    args = parser.parse_args()
    pause_file = RUN / 'pause.json'
    pause = json.loads(pause_file.read_text())
    pid = pause['solver_pid']
    try:
        state, start_ticks, command = identity(pid)
    except FileNotFoundError:
        raise RuntimeError('Suspended solver is gone; this run has no on-disk restart checkpoint') from None
    if start_ticks != pause['process_start_ticks'] or command.hex() != pause['command_bytes_hex']:
        raise RuntimeError('PID belongs to a different process; refusing to signal it')
    manifest = json.loads((RUN / 'run_manifest.json').read_text())
    if sha256(manifest['command'][0]) != pause['binary_sha256']:
        raise RuntimeError('Diagnostic solver binary changed since the pause')
    if args.check:
        print(json.dumps({'solver_pid': pid, 'process_state': state,
                          'suspended': state in ('T', 't'),
                          'last_logged_depth_cm': pause['last_logged_depth_cm'],
                          'disk_restart_checkpoint': False}, indent=2))
        return
    if state not in ('T', 't'):
        raise RuntimeError(f'Solver is not suspended (state={state})')
    os.kill(pid, signal.SIGCONT)
    pause['state'] = 'resumed'
    pause['resumed_unix'] = time.time()
    pause_file.write_text(json.dumps(pause, indent=2) + '\n')
    status_file = RUN / 'status.json'
    status = json.loads(status_file.read_text())
    status['state'] = 'running'
    status_file.write_text(json.dumps(status, indent=2) + '\n')
    print(f'Resumed existing 41x41 solver PID {pid}; log: {RUN / "run.log"}')


if __name__ == '__main__':
    main()
