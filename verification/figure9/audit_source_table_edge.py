"""Measure source-table support gaps against the discrete initial beam spectrum."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'fixed_score_investigation/source_table_edge_audit.json'
TABLES = {
    'shared': ROOT.parents[2] / 'BFPn_GPU/BFPn_CPU_Solver/water',
    'independent': ROOT.parents[2] / 'BFPn_GPU/results/fluka_sigma_refit'
                   / 'water_230_a4_protons_eventid_fit_20260903/secondary_source',
}
ng = 500
energies = 1 + (np.arange(ng) + .5) * 259 / ng
initial = np.exp(-.5 * ((energies - 230) / 1)**2) / np.sqrt(2 * np.pi)
result = {
    'grid': {'ng': ng, 'emin_MeV': 1, 'emax_MeV': 260,
             'initial_mean_MeV': 230, 'initial_sigma_MeV': 1},
    'note': ('The ratios describe missing source-table support in the initial '
             'discrete beam, not an estimate of the full-depth dose change.'),
    'tables': {},
}
for name, folder in TABLES.items():
    sigma = np.loadtxt(folder / 'cross_total.txt')
    mu_file = np.loadtxt(folder / 'data_cross.txt')[:, 2]
    # The solver copies raw rows into h_mu first, then indexes h_mu[Ng-1-j].
    if len(sigma) == ng - 1: sigma = np.r_[sigma, 0.0]
    if len(mu_file) == ng - 1: mu_file = np.r_[mu_file, 0.0]
    mu = mu_file[::-1]
    assert len(sigma) == len(mu) == ng
    missing = (sigma > 0) & (mu <= 0)
    total = float(np.dot(initial, sigma))
    result['tables'][name] = {
        'missing_groups': [int(j) for j in np.flatnonzero(missing)],
        'missing_energy_centers_MeV': [float(e) for e in energies[missing]],
        'missing_source_rates_cm_inverse': [float(s) for s in sigma[missing]],
        'initial_beam_mass_fraction': float(initial[missing].sum() / initial.sum()),
        'initial_source_rate_weight_fraction': float(np.dot(initial[missing], sigma[missing]) / total),
        'initial_weighted_source_rate_cm_inverse': float(total / initial.sum()),
    }
OUT.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
