#!/usr/bin/env python3
"""Compare the two larger Water sigma101 fits to the archived 300k fit."""
from pathlib import Path
import csv
import json

import numpy as np

from compare_fresh_water_sigma101 import stats
from verify_cuboid_baseline import sha256

RESULTS = Path(__file__).resolve().parent/'results'
INPUTS = {
    'old_300k_5pairs': ('sigma101-water-bone-aligned500-20261230', 260, 300_000, 3_000_000),
    'new_1200k_12pairs': ('sigma101-water-1-230-1200k-12pairs-20261230', 230, 1_200_000, 28_800_000),
    'new_300k_24pairs': ('sigma101-water-1-230-300k-24pairs-20261230', 230, 300_000, 14_400_000),
}
OUT = RESULTS/'sigma101-water-1-230-statistics-comparison-20261230'


def load(folder, cap, histories, total):
    p = RESULTS/folder/'water'
    m = json.loads((p/'manifest.json').read_text())
    assert m['energy_edges_MeV'] == [1,cap] and m['energy_groups'] == 500
    assert m['histories_per_run'] == histories and m['total_histories'] == total
    b = np.genfromtxt(p/'sigma101_bins.csv',delimiter=',',names=True)
    assert b['events101'].sum() == m['total_101'] and np.all(b['weighted_path_cm']>0)
    coeff = p/'primary_sigma101_gpu500_cm_inverse.txt'
    assert sha256(coeff) == m['table_sha256']
    np.testing.assert_array_equal(np.loadtxt(coeff),b['sigma101_cm_inverse'])
    np.testing.assert_allclose(b['weighted_101']/b['weighted_path_cm'],b['sigma101_cm_inverse'],rtol=1e-14)
    return b,p/'sigma101_bins.csv'


def project(b, low, high):
    a,z = b['E_low_MeV'],b['E_high_MeV']
    overlap = np.maximum(0,np.minimum(high[:,None],z)-np.maximum(low[:,None],a))
    np.testing.assert_allclose(overlap.sum(axis=1),high-low,rtol=0,atol=1e-12)
    weights = overlap/(z-a)
    return (weights @ b['weighted_101'])/(weights @ b['weighted_path_cm'])


def errors(low,high,new,ref):
    center = (low+high)/2
    result = {}
    for name,mask in (('1_to_230_MeV',np.ones(len(low),dtype=bool)),
                      ('20_to_230_MeV',low>=20.0)):
        record = stats(center[mask],new[mask],ref[mask])
        positive = mask & (ref>0)
        record['old_zero_rate_centers_MeV'] = center[mask & (ref==0)].tolist()
        record['mean_signed_relative_percent'] = float(100*np.mean((new[positive]-ref[positive])/ref[positive]))
        result[name] = record
    return result


def main():
    data = {k:load(*v) for k,v in INPUTS.items()}
    ref,ref_path = data['old_300k_5pairs']
    use = ref['E_high_MeV'] <= 230.0
    lo,hi,sigma = (ref[k][use] for k in ('E_low_MeV','E_high_MeV','sigma101_cm_inverse'))
    columns = {k:project(b,lo,hi) for k,(b,_) in data.items() if k != 'old_300k_5pairs'}
    output = {
        'inputs': {k:{'path':str(p.relative_to(RESULTS)),'sha256':sha256(p)} for k,(_,p) in data.items()},
        'comparison_grid': 'Complete bins of the older 1–260 MeV GPU grid wholly inside 1–230 MeV. Excludes the bin that straddles 230 MeV.',
        'covered_edges_MeV': [float(lo[0]),float(hi[-1])],
        'projection': 'Distribute each source bin count and path by its overlap fraction, sum each separately on the comparison grid, then divide.',
        'metrics_definition': 'Bins have equal weight. Absolute differences include old zero bins. Relative differences divide each bin by its reference value and omit zero reference bins.',
        'versus_old_300k_5pairs': {key:errors(lo,hi,value,sigma) for key,value in columns.items()},
    }
    a,b = (data[k][0] for k in ('new_1200k_12pairs','new_300k_24pairs'))
    for edge in ('E_low_MeV','E_high_MeV'):
        np.testing.assert_array_equal(a[edge],b[edge])
    output['new_1200k_versus_new_300k_native_1_to_230'] = errors(a['E_low_MeV'],a['E_high_MeV'],
                                                               a['sigma101_cm_inverse'],b['sigma101_cm_inverse'])
    OUT.mkdir(exist_ok=True)
    with (OUT/'pointwise.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['E_low_MeV','E_high_MeV','old_sigma_cm_inverse',*columns,
                         *(k+'_relative_percent' for k in columns)])
        for i,base in enumerate(sigma):
            values = [v[i] for v in columns.values()]
            writer.writerow([lo[i],hi[i],base,*values,*(100*(v/base-1) if base>0 else '' for v in values)])
    text = json.dumps(output,indent=2,allow_nan=False)+'\n'
    (OUT/'metrics.json').write_text(text)
    print(text,end='')


if __name__ == '__main__':
    main()
