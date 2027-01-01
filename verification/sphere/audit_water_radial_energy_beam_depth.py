#!/usr/bin/env python3
"""Compare the archived C-source GPU scores to rotationally equivalent FLUKA beam-depth scores."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

from run_sphere import SphereGeometry
import run_water_radial_energy_sweep as sweep


def main():
    baseline = sweep.baseline
    out = sweep.OUT / 'beam-depth-control'
    baseline.OUT = out
    axial = SphereGeometry(20, 0, 0)
    energies = (180, 230)
    # Rotating the sphere and its radial source together puts the same chord on
    # AB. The original FLUKA scoring routine then measures beam depth directly.
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(baseline.run_fluka, f'water{e}', 'water', float(e), 1.,
                            'radial', 'A', axial, seed)
                for e in energies for seed in baseline.helper.SEEDS]
        for job in jobs:
            job.result()

    result = {}
    for e in energies:
        case = f'water{e}'
        base = out / case
        scores = []
        for seed in baseline.helper.SEEDS:
            run = base / 'fluka' / 'radial' / 'A' / str(seed)
            status = json.loads((run / 'status.json').read_text())
            if (status['state'] != 'complete' or status['geometry'] != axial.metadata()
                    or status['energy_MeV'] != e or status['histories'] != 200000
                    or status['material'] != 'water'):
                raise ValueError(f'Unexpected FLUKA input or status: {run}')
            f = sweep.read(run / 'idd.csv')
            np.testing.assert_array_equal(f['depth_cm'], baseline.helper.X)
            scores.append(np.column_stack((f['beam_primary'], f['beam_primary'] + f['chart'])))
        reference = np.mean(scores, axis=0)
        root, name = ((sweep.ARCHIVE, 'gpu_water230_tables') if e == 230 else (sweep.OUT, 'gpu'))
        g = sweep.read(root / case / name / 'radial' / 'C' / 'idd_beam.csv')
        x = baseline.helper.X
        np.testing.assert_allclose(g['beam_depth_cm'], x, atol=1e-12, rtol=0)
        gpu = np.column_stack((g['primary'], g['total']))
        np.savetxt(base / 'idd_beam_comparison.csv', np.column_stack((x, gpu, reference)),
                   delimiter=',', comments='', header=','.join(('beam_depth_cm', *sweep.COLUMNS[1:])))
        result[e] = sweep.metrics(x, gpu, reference)
        print(f'{case}: beam-depth primary/total peak bias '
              f'{result[e]["primary"]["peak_bias_percent"]:+.3f}% / '
              f'{result[e]["total"]["peak_bias_percent"]:+.3f}%', flush=True)
    sweep.write(out / 'metrics.json', result)


if __name__ == '__main__':
    main()
