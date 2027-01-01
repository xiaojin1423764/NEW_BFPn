#!/usr/bin/env python3
"""Build a 700-group Water330 FLUKA ICODE=101 rate table for the energy sweep."""
from pathlib import Path
import json
import numpy as np

import analyze_water230_source_lineage as lineage
import build_water230_joint_source as joint
import run_sigma101_material_cases as sigma
from run_water230_chart_deposition import hooks as original_hooks
from run_water230_full_fine_t import digest

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/water330-energy-sweep-20261228'
NG, EMIN, H = 700, 1.0, .518
CENTERS = EMIN + (np.arange(NG) + .5) * H
SEEDS = (1330281, 2330281, 3330281)
HISTORIES = 200000


def configure_grid():
    for module in (lineage, joint, sigma):
        module.NG = NG
        module.EMIN = EMIN
        module.H = H
        module.CENTERS = CENTERS
    joint.EDGES = EMIN + np.arange(NG + 1) * H


def main():
    configure_grid()
    sigma.WORK = OUT
    OUT.mkdir(parents=True, exist_ok=True)
    def high_energy_hooks(histories):
        result = original_hooks(histories)
        assert result.count('NBIN=500') == 1
        result = result.replace('NBIN=500', f'NBIN={NG}', 1)
        assert result.count('EMAX=260.0D0') == 1
        return result.replace('EMAX=260.0D0', f'EMAX={EMIN + NG * H:.1f}D0', 1)
    sigma.hooks = high_energy_hooks
    calibration = OUT / 'fluka' / 'water330-calibration'
    for seed in SEEDS:
        sigma.fluka_one(('water230', 330, seed, HISTORIES, calibration / str(seed)))
    rows = [lineage.read(calibration / str(seed)) for seed in SEEDS]
    track = np.sum([row[3][:, 1] for row in rows], axis=0)
    counts = np.sum([row[3][:, 5] for row in rows], axis=0)
    weighted = np.sum([row[3][:, 6] for row in rows], axis=0)
    old = np.loadtxt(ROOT / 'results/water230-joint-elastic-20261217/analysis/primary_sigma101_cm_inverse.txt')
    old_centers = 1.0 + (np.arange(old.size) + .5) * H
    table = np.interp(CENTERS, old_centers, old, left=old[0], right=old[-1])
    grouped = []
    for i in range(0, NG, 20):
        sl = slice(i, min(i + 20, NG))
        low = EMIN + i * H
        path = float(track[sl].sum())
        events = float(counts[sl].sum())
        rate = float(weighted[sl].sum() / path) if path > 0 else np.nan
        reliable = bool(events >= 200 and low >= 11 and path > 0)
        grouped.append((float(CENTERS[sl].mean()), low, events, path, rate, reliable))
    grouped = np.asarray(grouped, dtype=float)
    reliable = grouped[:, 5] > .5
    x, y = grouped[reliable, 0], grouped[reliable, 4]
    if len(x) < 5 or x[0] > 200 or x[-1] < 323:
        raise RuntimeError(f'Insufficient reliable Water330 sigma101 coverage: {x[0] if len(x) else None}..{x[-1] if len(x) else None} MeV')
    use = (CENTERS >= x[0]) & (CENTERS <= x[-1])
    table[use] = np.interp(CENTERS[use], x, y)
    out_table = OUT / 'input' / 'water330_primary_sigma101_cm_inverse.txt'
    out_table.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_table, table, fmt='%.17g')
    np.savetxt(OUT / 'water330_sigma101_bins_20group.csv', grouped, delimiter=',', comments='',
               header='center_MeV,low_edge_MeV,events101,weighted_primary_path_cm,sigma101_cm_inverse,reliable')
    manifest = {
        'case': 'water330', 'material': 'water', 'histories_per_seed': HISTORIES,
        'seeds': list(SEEDS), 'energy_grid': {'groups': NG, 'minimum_MeV': EMIN, 'width_MeV': H,
        'upper_edge_MeV': EMIN + NG * H}, 'reliable_sigma101_range_MeV': [float(x[0]), float(x[-1])],
        'sigma101_table_sha256': digest(out_table),
        'event_path_definition': 'weighted primary ICODE=101 events / actual weighted primary track length, pooled across FLUKA seeds in 20 fine groups',
        'table_composition': 'Use the independent FLUKA Water230 sigma101 table below the reliable Water330 range; replace the overlap and high-energy bins with Water330 rates. This makes one shared table for all six beam energies without inventing unmeasured low-energy values.',
        'interpolation': 'linear between reliable Water330 20-group centres; below the Water330 range, interpolate the independent Water230 FLUKA sigma101 table; beyond reliable Water330 coverage, retain the existing table tail.',
        'bin_statistics': {'minimum_reliable_events': 200, 'minimum_reliable_low_edge_MeV': 11},
        'source_files': {str(p): digest(p / 'manifest.json') for p in (calibration / str(seed) for seed in SEEDS)},
        'table_note': 'This file is a 700-value table. Only bins inside the reported reliable range are newly measured from Water330.'
    }
    low = (CENTERS >= x[0]) & (CENTERS <= min(x[-1], 234.1))
    prior_interp = np.interp(CENTERS[low], old_centers, old)
    new_interp = np.interp(CENTERS[low], x, y)
    positive = prior_interp > 0
    overlap = {'overlap_groups': int(low.sum()), 'positive_prior_groups': int(positive.sum()),
               'mean_abs_percent_difference_where_prior_positive': float(np.mean(np.abs(new_interp[positive] / prior_interp[positive] - 1) * 100)),
               'max_abs_percent_difference_where_prior_positive': float(np.max(np.abs(new_interp[positive] / prior_interp[positive] - 1) * 100))}
    manifest['overlap_check'] = overlap
    samples = np.concatenate([row[0] for row in rows])
    k, cut, ek, coverage, _ = joint.energy(samples, track)
    input_dir = OUT / 'input'
    source_info = sigma.write_birth_table(input_dir, 11, k, cut, ek, coverage)
    manifest['matched_101_birth_source_angle11'] = source_info
    manifest['matched_101_birth_source_sha256'] = digest(input_dir / 'joint_source_angle11.bin')
    (OUT / 'water330_sigma101_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2), flush=True)

if __name__ == '__main__':
    main()
