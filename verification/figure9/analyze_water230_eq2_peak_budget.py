#!/usr/bin/env python3
"""Split the Water230 total-IDD excess at matched depths, without peak normalization."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_dose_formula_matrix import refs
from run_water230_full_fine_t import digest, write


def analyze(work):
    out = work / 'eq2_peak_budget'
    out.mkdir(exist_ok=True)
    raw = {}
    hashes = {}
    for name in ('new_T', 'old_T_control'):
        dpath = work / name / 'dose_components_audit.csv'
        status = json.loads((dpath.parent / 'status.json').read_text())
        hashes[name] = digest(dpath)
        if not status['complete'] or hashes[name] != status['output_sha256'][dpath.name]:
            raise RuntimeError(f'Unverified dose file: {dpath}')
        raw[name] = np.genfromtxt(dpath, delimiter=',', names=True)
    data = raw['new_T']
    x = np.arange(1, 2001) * .02
    for dose in raw.values():
        np.testing.assert_allclose(dose['depth_cm'], x, rtol=0, atol=2e-11)
        np.testing.assert_allclose(dose['last_total'], dose['primary_material'] + dose['secondary_material'],
                                   rtol=0, atol=1e-10)
    fx, reference, ref_hashes = refs('water230')
    ref_p = np.interp(x, fx, reference['primary_continuous'])
    ref_total = np.interp(x, fx, reference['total_eq108_109'])
    ref_remainder = ref_total - ref_p
    p = data['primary_continuous']
    primary_loss = data['primary_material'] - p
    remainder = data['last_total'] - p
    primary_delta = p - ref_p
    rem_delta = remainder - ref_remainder
    total_delta = data['last_total'] - ref_total
    np.testing.assert_allclose(total_delta, primary_delta + rem_delta, rtol=0, atol=1e-12)
    columns = dict(depth_cm=x, new_T_total=data['last_total'], old_T_total=raw['old_T_control']['last_total'],
                   fluka_total=ref_total, new_T_primary_continuous=p, fluka_BEAMPART=ref_p,
                   new_T_remainder=remainder, fluka_remainder=ref_remainder,
                   total_excess=total_delta, primary_excess=primary_delta, remainder_excess=rem_delta,
                   primary_loss_score=primary_loss, transported_secondary_score=data['secondary_material'],
                   direct_primary_T_score=p-data['primary_stopping'],
                   last_halfstep_source_proxy=data['source_energy'],
                   total_less_source_proxy=data['last_total']-data['source_energy'])
    i = int(np.argmax(data['last_total']))
    j = int(np.argmin(abs(x-fx[reference['total_eq108_109'].argmax()])))
    full = x > 0
    window = (x > 30) & (x <= 35)
    checks = dict(at_model_peak={k:float(v[i]) for k,v in columns.items()},
                  near_reference_peak={k:float(v[j]) for k,v in columns.items()},
                  endpoint_sum_full_MeV={k:float(v[full].sum()*.02) for k,v in columns.items() if k!='depth_cm'},
                  endpoint_sum_30_to_35_cm_MeV={k:float(v[window].sum()*.02) for k,v in columns.items() if k!='depth_cm'},
                  solver_dose_sha256=hashes, reference_sha256=ref_hashes,
                  method='Signed endpoint rectangle sums at dx=0.02 cm; FLUKA linearly interpolated at the same depths. No depth shift or peak normalization. Remainder is total minus modeled primary continuous or FLUKA BEAMPART and is not a species match. Source probe is a saved half-step score, not the CN ledger.')
    write(out / 'budget.json', checks)
    with (out / 'budget_by_depth.csv').open('w', newline='') as f:
        table = csv.writer(f)
        table.writerow(columns)
        table.writerows(zip(*columns.values()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    for key, label in [('new_T_total','New T: total'),('fluka_total','FLUKA total'),
                       ('new_T_primary_continuous','New T: primary continuous'),('fluka_BEAMPART','FLUKA BEAMPART')]:
        axes[0].plot(x, columns[key], label=label, linestyle='--' if key.startswith('fluka') else '-')
    for y, label in [(total_delta,'Total excess'),(primary_delta,'Primary continuous − BEAMPART'),
                     (rem_delta,'Remainder excess')]:
        axes[1].plot(x,y,label=label)
    for ax in axes:
        ax.axvline(x[i], color='0.5', linestyle=':', linewidth=1)
        ax.set(xlim=(30,35), xlabel='Depth (cm)', ylabel='IDD (MeV/cm per incident proton)')
        ax.grid(alpha=.25)
        ax.legend(loc='upper left', fontsize=8)
    axes[0].set_title('Absolute IDD comparison')
    axes[1].set_title('Matched-depth excess, split by score')
    fig.savefig(out / 'peak_budget.pdf')
    plt.close(fig)
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.workspace.resolve())['at_model_peak'], indent=2))
