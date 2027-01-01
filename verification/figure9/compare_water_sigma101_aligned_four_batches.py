#!/usr/bin/env python3
"""Compare four directly aligned Water sigma101 tables on the 1–260 MeV GPU grid."""
import json

import numpy as np

from compare_fresh_water_sigma101 import stats
from compare_water_sigma101_more_histories import RESULTS, load
from run_aligned_sigma101_calibration import BEAMS, collect, digest

BASE = 'sigma101-water-1-260-300k-12pairs-20261230'
LARGER = 'sigma101-water-1-260-300k-24pairs-20261230'
OUT = RESULTS/'sigma101-water-1-260-statistics-comparison-20261230'
TABLES = {
    '300k_12pairs': (BASE,260,300_000,7_200_000),
    '300k_24pairs': (LARGER,260,300_000,14_400_000),
    '600k_5pairs': ('sigma101-water-aligned500-paired600k-20261230',260,600_000,6_000_000),
    '1200k_12pairs': ('sigma101-water-1-260-1200k-12pairs-20261230',260,1_200_000,28_800_000),
}


def subset():
    source = RESULTS/LARGER
    dest = RESULTS/BASE
    parent = json.loads((source/'water/manifest.json').read_text())
    assert parent['energy_edges_MeV'] == [1,260] and len(parent['runs']) == 48
    paths = []
    for beam,pairs in zip(BEAMS,(2,2,2,3,3)):
        # Select paired seeds in ascending order within each incident energy,
        # before looking at the tally. Each energy keeps half of its pairs.
        available = sorted(p for p in parent['runs'] if p.split('/')[2] == str(beam))
        assert len(available) == 4*pairs
        for rel in available[:2*pairs]:
            p = source/rel
            state = p/'manifest.json'
            assert digest(state) == parent['runs'][rel]
            meta = json.loads(state.read_text())
            assert meta['histories'] == 300_000 and meta['beam_MeV'] == beam
            assert digest(p/'lineage001_PRIMARY_REMOVAL.csv') == meta['scores_sha256']
            paths.append(p)
    assert len(paths) == 24
    dest.mkdir(exist_ok=True)
    collect(dest,'water',paths,300_000,energy_max=260.,source_root=source)


def main():
    subset()
    tables = {name:load(*spec) for name,spec in TABLES.items()}
    reference = tables['300k_12pairs'][0]
    energy = reference['energy_MeV']
    sigma = reference['sigma101_cm_inverse']
    positive = reference['events101']>0
    np.testing.assert_array_equal(positive,sigma>0)
    windows = {'20_to_250_MeV':positive & (energy>=20) & (energy<=250),
               '1_to_260_MeV_nonzero_reference':positive}
    columns = [reference['E_low_MeV'],reference['E_high_MeV'],energy,reference['events101'],sigma]
    header = ['E_low_MeV','E_high_MeV','energy_MeV','reference_events','reference_sigma_cm_inverse']
    result = {}
    zero_centers = {}
    for name,(data,_) in list(tables.items())[1:]:
        for field in ('E_low_MeV','E_high_MeV','energy_MeV'):
            np.testing.assert_array_equal(data[field],reference[field])
        other = data['sigma101_cm_inverse']
        other_positive = data['events101']>0
        np.testing.assert_array_equal(other_positive,other>0)
        eligible = positive & other_positive
        zero_centers[name] = dict(comparison=energy[~other_positive].tolist(),
                                  excluded_either_table=energy[~eligible].tolist())
        rel = np.divide(100*(other-sigma),sigma,out=np.full(sigma.shape,np.nan),where=eligible)
        columns.extend([other,rel])
        header.extend([name+'_sigma_cm_inverse',name+'_relative_difference_percent'])
        result[name] = {label:stats(energy[both],other[both],sigma[both])
                        for label,mask in windows.items() if (both := mask & eligible).any()}
    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT/'four_batches_pointwise.csv',np.column_stack(columns),delimiter=',',comments='',header=','.join(header))
    report = dict(reference='300k_12pairs',
        reference_subset='First half of the seed pairs by seed ID for each beam in the 300k 24-pair batch. Pool raw counts and path before division.',
        reference_zero_centers_MeV=energy[~positive].tolist(),
        zero_centers_MeV_by_comparison=zero_centers,
        zero_count_filter='For each pair, exclude a matched energy group if either table has zero recorded events.',
        comparison_grid='500 identical bins, 1–260 MeV. Use bin centers for window selection, no rebinning.',
        inputs={name:{'file':str(path.relative_to(RESULTS)), 'sha256':digest(path),
                      'total_histories':TABLES[name][-1]} for name,(_,path) in tables.items()},metrics=result)
    text = json.dumps(report,indent=2,allow_nan=False)+'\n'
    (OUT/'four_batches_metrics.json').write_text(text)
    print('Reference zero-bin centers:',report['reference_zero_centers_MeV'])
    for name,metrics in result.items():
        for label,m in metrics.items():
            print(f'{name} {label}: {m["n"]} bins, {m["relative_MAE_percent"]:.5f}% / {m["relative_RMSE_percent"]:.5f}%')


if __name__ == '__main__':
    main()
