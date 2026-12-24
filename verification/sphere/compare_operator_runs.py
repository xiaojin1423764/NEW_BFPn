#!/usr/bin/env python3
"""Check that performance changes preserve all saved solver diagnostics."""
import argparse
import json
from pathlib import Path
import re

import numpy as np


def compare(reference, candidate):
    def configuration(folder):
        cmd = json.loads((folder/'profile_manifest.json').read_text())['command']
        cmd[0] = '<binary>'
        cmd[cmd.index('--output-dir')+1] = '<output>'
        return cmd
    if configuration(reference) != configuration(candidate):
        raise ValueError('Numerical configurations differ')
    result = {}
    for suffix in ('*.txt', '*.csv'):
        for path in sorted(reference.glob(suffix)):
            other = candidate/path.name
            if not other.exists():
                raise ValueError('Missing output: '+str(other))
            equal = path.read_bytes() == other.read_bytes()
            entry = dict(byte_identical=equal)
            if not equal:
                delimiter = ',' if path.suffix == '.csv' else None
                skip = 1 if delimiter else 0
                a = np.loadtxt(path, delimiter=delimiter, skiprows=skip, ndmin=2)
                b = np.loadtxt(other, delimiter=delimiter, skiprows=skip, ndmin=2)
                if a.shape != b.shape or not np.isfinite(b).all():
                    raise ValueError('Invalid candidate: '+path.name)
                entry.update(max_absolute=float(np.max(np.abs(a-b))),
                             max_scaled=float(np.max(np.abs(a-b)/np.maximum(1., np.abs(a)))))
                # These outputs use cross-block atomicAdd. The angular moment
                # is a conservation residual near 1e-16; allow only rounding
                # at that scale. All deterministic reductions stay identical.
                atomic_atol = {'sphere_dose_planes.csv': 1e-12,
                               'idd_angle_102a_output.txt': 1e-28,
                               'idd_total_angle_102a_output.txt': 1e-28}
                if path.name not in atomic_atol or not np.allclose(a,b,rtol=1e-12,atol=atomic_atol[path.name]):
                    raise ValueError('Numerical regression: '+path.name+' '+str(entry))
            result[path.name] = entry
    for folder in (reference, candidate):
        log = (folder/'run.log').read_text()
        for line in re.findall(r'PCG_AUDIT id=.*', log):
            for field in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'):
                if not re.search(field+r'=0(?: |$)', line):
                    raise ValueError('Failed PCG audit: '+line)
    timing = lambda folder: float(re.search(r'total\s+[\d.]+ s, per step ([\d.]+) s',
                                             (folder/'run.log').read_text()).group(1))
    original, optimized = timing(reference), timing(candidate)
    return dict(reference=str(reference.resolve()), candidate=str(candidate.resolve()),
                reference_seconds_per_step=original, candidate_seconds_per_step=optimized,
                speedup=original/optimized, files=result)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    result=compare(args.reference,args.candidate)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
