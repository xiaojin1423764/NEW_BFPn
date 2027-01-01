#!/usr/bin/env python3
"""Measure the primary nuclear-elastic energy-loss tails in saved radial FLUKA runs."""
import json
import re

import numpy as np

import run_water_radial_energy_sweep as sweep


def read_event(run, table, columns):
    return np.loadtxt(run / f'lineage001_{table}.csv', delimiter=',', skiprows=1,
                      usecols=columns, ndmin=2)


def audit(run, energy, R):
    status = json.loads((run / 'status.json').read_text())
    if status['state'] != 'complete' or status['energy_MeV'] != energy:
        raise ValueError(f'Unexpected FLUKA input or status: {run}')
    out = (run / 'lineage001.out').read_text()
    proton = re.search(r'(?m)^\s*1\s+PROTON\s*$', out)
    if proton:
        out = out[proton.start():]
    if 'Mass:  0.9382723100' not in out:
        raise ValueError(f'Unexpected FLUKA proton mass: {run}')
    hook_mass = float(re.search(r'ETRACK\s*-\s*([.\d]+)D0', (run / 'lineage.f').read_text())[1])
    offset = 1000*(.9382723100 - hook_mass)
    n = read_event(run, 'NUCLEAR_EVENTS', (0, 1, 2, 7, 8))
    r = read_event(run, 'RESTART', (0, 1, 5))
    g = read_event(run, 'GEN_PROTONS', (0, 2))
    np.testing.assert_array_equal(n[:, 1], np.arange(1, len(n)+1))
    elastic = n[:, 2] == 100
    ids = r[:, 1].astype(int)-1
    np.testing.assert_array_equal(r[:, 0], n[ids, 0])
    np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(elastic))
    restart = np.full(len(n), np.nan)
    restart[ids] = r[:, 2]-offset
    candidate = g[:, 0].astype(int)-1
    residual = abs(restart[candidate]-g[:, 1])
    near = residual < 1e-5
    chosen = residual < 1e-6
    np.testing.assert_array_equal(np.sort(candidate[near]), np.flatnonzero(elastic))
    np.testing.assert_array_equal(np.sort(candidate[chosen]), np.flatnonzero(elastic))
    initial, final = n[candidate[chosen], 3]-offset, g[chosen, 1]
    dE = initial-final
    if dE.min() < -1e-7:
        raise ValueError(f'Unexpected energy gain: {run}')
    dR = R(initial)-R(final)
    w = n[candidate[chosen], 4]
    high = dE >= 20
    cases = n[candidate[chosen], 0]
    return dict(histories=status['histories'], matched=len(dE),
                histories_with_20MeV_loss=int(len(np.unique(cases[high]))),
                events_with_20MeV_loss=int(high.sum()), total_E_loss=float(np.dot(w,dE)),
                total_range_loss=float(np.dot(w,dR)), max_restart_match_error_MeV=float(residual[chosen].max()))


def main():
    s = sweep.read(sweep.baseline.STOP / 'water' / 'paper_water_230_stopping001_PWATER_GETLET.csv')
    x = np.linspace(1, 260, 100001)
    inv = 1/np.interp(x,s['energy_MeV'],s['stopping_MeV_per_cm'])
    integral = np.r_[0,np.cumsum(.5*(inv[1:]+inv[:-1])*np.diff(x))]
    result = {}
    for case, energy in [('water100',100), ('water150',150), ('water180',180), ('water230',230), ('bone230',230)]:
        # Use the stopping table for the material being compared.
        if case == 'bone230':
            s = sweep.read(sweep.baseline.STOP / 'paper_bone_230_primary_stopping001_PBONE_GETLET.csv')
            inv = 1/np.interp(x,s['energy_MeV'],s['stopping_MeV_per_cm'])
            integral = np.r_[0,np.cumsum(.5*(inv[1:]+inv[:-1])*np.diff(x))]
        root = sweep.OUT if energy in (150,180) else sweep.ARCHIVE
        rows = [audit(run, energy, lambda v: np.interp(v,x,integral))
                for run in sorted((root/case/'fluka'/'radial').glob('*/*'))]
        if len(rows) != 4:
            raise ValueError(f'Expected two source sides with two seeds each: {case}')
        n = sum(row['histories'] for row in rows)
        count = sum(row['histories_with_20MeV_loss'] for row in rows)
        result[case] = dict(histories=n, histories_with_20MeV_loss=count,
                            percent_with_20MeV_loss=100*count/n,
                            range_loss_cm_per_history=sum(row['total_range_loss'] for row in rows)/n,
                            energy_loss_MeV_per_history=sum(row['total_E_loss'] for row in rows)/n,
                            per_run=rows)
        print(case, {k:v for k,v in result[case].items() if k!='per_run'}, flush=True)
    sweep.write(sweep.OUT/'radial_elastic_event_audit.json', result)


if __name__ == '__main__':
    main()
