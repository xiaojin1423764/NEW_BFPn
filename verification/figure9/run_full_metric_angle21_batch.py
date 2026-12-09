"""Sequential, resumable 21x21 smoke/full runs and 11-to-21 comparison."""
import json
import os
from pathlib import Path
import subprocess
import time
from run_full_metric_case import run, BASE

OUT = BASE.with_name('full_metric_four_cases_angle21')

def main():
    status = {'started_unix': time.time(), 'complete': False, 'completed': []}
    target = OUT / 'batch_status.json'
    try:
        for smoke in (True, False):
            for case in ('water100', 'water230', 'bone100', 'bone230'):
                for method in ('pcg', 'galerkin'):
                    stage = 'smoke' if smoke else 'fluka_S'
                    status['current'] = f'{case}/{method}/{stage}'
                    target.write_text(json.dumps(status, indent=2)+'\n')
                    path = OUT/case/method/stage/'status.json'
                    if not (path.exists() and json.loads(path.read_text()).get('complete')):
                        run(case, method, smoke=smoke, angle=21)
                    status['completed'].append(status['current'])
        import analyze_full_metric_cases
        import analyze_full_metric_refinement
        analyze_full_metric_cases.main(21)
        analyze_full_metric_refinement.main()
        status.update(complete=True, seconds=time.time()-status['started_unix'], current=None)
    except BaseException as exc:
        status['error'] = repr(exc)
        raise
    finally:
        target.write_text(json.dumps(status, indent=2)+'\n')

if __name__ == '__main__':
    main()
