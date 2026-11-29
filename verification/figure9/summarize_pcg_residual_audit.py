"""Collect true PCG residuals and the effect of removing the breakdown floor."""
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent / 'pcg_residual_audit'


def audit_lines(folder):
    text = (folder / 'run.log').read_text()
    return [line for line in text.splitlines() if line.startswith('PCG_AUDIT ')]


def fields(line):
    return {key: value for key, value in
            re.findall(r'([A-Za-z_][A-Za-z0-9_-]*)=([^ ]+)', line)}


summary = {}
for kind in ('reduced_n11_screened', 'reduced_n21_screened',
             'reduced_n11_nofloor', 'reduced_n21_nofloor',
             'full_n11_peak', 'full_n21_peak'):
    folder = ROOT / kind
    status_path = folder / 'status.json'
    if not status_path.exists() or not json.loads(status_path.read_text()).get('complete'):
        continue
    summary[kind] = {'status': json.loads(status_path.read_text()),
                     'audits': [fields(line) for line in audit_lines(folder)]}

for n in (11, 21):
    base = ROOT / f'reduced_n{n}_screened/idd_total_output.txt'
    corrected = ROOT / f'reduced_n{n}_nofloor/idd_total_output.txt'
    if not (base.exists() and corrected.exists()):
        continue
    x = np.loadtxt(base)
    y = np.loadtxt(corrected)
    assert np.array_equal(x[:, 0], y[:, 0])
    xn = np.maximum(x[:, 1], 0) / max(x[:, 1])
    yn = np.maximum(y[:, 1], 0) / max(y[:, 1])
    summary[f'reduced_n{n}_effect'] = {
        'raw_idd_max_abs_difference': float(np.max(np.abs(x[:, 1] - y[:, 1]))),
        'normalized_idd_max_difference_pp': float(100 * np.max(np.abs(xn - yn))),
        'peak_ratio_corrected_to_baseline': float(max(y[:, 1]) / max(x[:, 1])),
    }

(ROOT / 'summary.json').write_text(json.dumps(summary, indent=2))
for name, result in summary.items():
    print(name, result)
