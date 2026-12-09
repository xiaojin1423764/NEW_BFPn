"""Finish current water100 run, stop remaining queue, analyze only water100."""
import json
import os
from pathlib import Path
import signal
import time
from run_full_metric_case import BASE, finalize
import analyze_full_metric_cases as comparison
import analyze_full_metric_refinement as refinement

base = BASE.with_name('full_metric_four_cases_angle21')
solver_pid, queue_pid = 68898, 66391
while True:
    proc = Path(f'/proc/{solver_pid}/stat')
    if not proc.exists() or proc.read_text().split(') ', 1)[1].startswith('Z'):
        break
    time.sleep(10)
# The stopped queue cannot start further cases. End only its controller.
os.kill(queue_pid, signal.SIGKILL)
output = base/'water100/galerkin/fluka_S'
manifest = json.loads((output/'run_manifest.json').read_text())
finalize('water100', 'galerkin', output, 2000, .005,
         Path(manifest['stopping_table']), manifest['started_unix'], 21)
status = json.loads((base/'batch_status.json').read_text())
status['completed'].append('water100/galerkin/fluka_S')
status.update(current=None, complete=False, paused_by_user=True,
              reason='Finish and analyze water100 only; other cases not started.')
(base/'batch_status.json').write_text(json.dumps(status, indent=2)+'\n')
analysis = base/'water100_analysis'
comparison.main(21, cases=('water100',), output_base=analysis)
refinement.main(cases=('water100',), output_base=analysis)
print('Water100 analysis complete; remaining full cases not started.', flush=True)
