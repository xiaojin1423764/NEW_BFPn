import os, signal, time, json
from pathlib import Path
base = Path(__file__).resolve().parent
psi_pid = 10314
water_pid = json.loads((base / 'pipeline_job.json').read_text())['pid']
psi_start = Path(f'/proc/{psi_pid}/stat').read_text().split()[21]
state_file = base / 'psi_pause_status.json'

def resume(*args):
    try:
        if Path(f'/proc/{psi_pid}/stat').read_text().split()[21] == psi_start:
            os.kill(psi_pid, signal.SIGCONT)
        state_file.write_text(json.dumps({'state': 'resumed', 'psi_pid': psi_pid, 'unix': time.time()}, indent=2))
    except FileNotFoundError:
        pass
    if args:
        raise SystemExit(0)

signal.signal(signal.SIGTERM, resume)
signal.signal(signal.SIGINT, resume)
try:
    os.kill(psi_pid, signal.SIGSTOP)
    state_file.write_text(json.dumps({'state': 'paused_for_water', 'psi_pid': psi_pid, 'water_pipeline_pid': water_pid, 'unix': time.time()}, indent=2))
    while True:
        try:
            if Path(f'/proc/{water_pid}/stat').read_text().split()[2] == 'Z':
                break
        except FileNotFoundError:
            break
        time.sleep(5)
finally:
    resume()
