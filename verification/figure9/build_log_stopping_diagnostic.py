"""Build approximate Bethe stopping controls from PBONE's FLUKA log parameters.

These are NOT exported FLUKA stopping tables: shell, Barkas, Bloch, Mott and
nuclear-stopping corrections are not reconstructed by this script.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / 'docs/projected_boltzmann/solver'))
from full_metric_solver import MATERIALS, material_coefficients, mean_excitation_ev

OUT = ROOT / 'range_shift_diagnostic/log_stopping_controls'
LOG = ROOT.parents[2] / 'BFPn_GPU/fluka_inputs/paper_homogeneous/bone_230/paper_bone_230001.out'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    content = LOG.read_text()
    section = content.split('dp/dx : material number  28 "PBONE   "')[1].split('Sigtab :')[0]
    match = re.search(r'Average excitation energy\s*:\s*([\d.E+-]+) eV, weighted Z/A\s*:\s*([\d.E+-]+)', section)
    excitation, za = map(float, match.groups())
    params = {key: float(value) for key, value in re.findall(r'(X0|X1|C|A|m|D0)\s*=\s*([\d.E+-]+)', section)}
    assert set(params) == {'X0', 'X1', 'C', 'A', 'm', 'D0'}
    density, composition = MATERIALS['bone']
    baseline_za = sum(e.weight * e.z / e.a for e in composition)
    baseline_i = np.exp(sum(e.weight * e.z / e.a * np.log(mean_excitation_ev(e.z))
                           for e in composition) / baseline_za)
    energies = np.linspace(1., 260., 25901)
    _, stopping, _, _, _ = material_coefficients('bone', energies)
    baseline = density * stopping
    mp, me = 938.3, .51099895
    beta2 = energies * (energies + 2 * mp) / (energies + mp)**2
    gamma = 1 + energies / mp
    x = np.log10(np.sqrt(beta2) * gamma)
    delta = np.zeros_like(x)
    middle = (x >= params['X0']) & (x < params['X1'])
    upper = x >= params['X1']
    delta[middle] = 2 * np.log(10) * x[middle] + params['C'] + params['A'] * (params['X1'] - x[middle])**params['m']
    delta[upper] = 2 * np.log(10) * x[upper] + params['C']
    low = x < params['X0']
    delta[low] = params['D0'] * 10**(2 * (x[low] - params['X0']))
    i_only = baseline + density * .307 * baseline_za / beta2 * np.log(baseline_i / excitation)
    iza = i_only * za / baseline_za
    # Tmax correction to the infinite-projectile-mass approximation, with
    # the same K and proton mass as the baseline to isolate this term.
    tmax_denominator = 1 + 2 * gamma * me / mp + (me / mp)**2
    finite_mass = iza - density * .307 * za / beta2 * .5 * np.log(tmax_denominator)
    density_corrected = finite_mass - density * .307 * za / beta2 * .5 * delta
    controls = {'baseline': baseline, 'log_I_only': i_only,
                'log_I_ZA': iza, 'log_I_ZA_Tmax_delta': density_corrected}
    metadata = {
        'source_log': str(LOG), 'source_log_sha256': hashlib.sha256(LOG.read_bytes()).hexdigest(),
        'material': 'PBONE', 'density_g_cm3': density, 'log_I_eV': excitation, 'log_Z_over_A': za,
        'baseline_I_eV': float(baseline_i), 'baseline_Z_over_A': baseline_za,
        'sternheimer_parameters': params, 'max_density_effect_1_260_MeV': float(delta.max()),
        'scope': 'Approximate Bethe controls from rounded FLUKA log parameters; not actual FLUKA S(E).',
        'omitted': ['shell correction', 'Barkas correction', 'Bloch correction', 'Mott correction', 'nuclear stopping'],
    }
    for name, values in controls.items():
        table = OUT / f'{name}.csv'
        np.savetxt(table, np.column_stack([energies, values]), delimiter=',',
                   header='energy_MeV,stopping_MeV_per_cm', comments='')
    np.savetxt(OUT / 'stopping_comparison.csv', np.column_stack([energies] + list(controls.values())),
               delimiter=',', header=','.join(['energy_MeV'] + list(controls)), comments='')
    # Positive delta_R means the original S(E) gives a longer CSDA range.
    bands = []
    for lo, hi in ((1, 10), (10, 30), (30, 50), (50, 100), (100, 150), (150, 230)):
        mask = (energies >= lo) & (energies <= hi)
        item = {'energy_low_MeV': lo, 'energy_high_MeV': hi}
        for name, values in controls.items():
            item[f'{name}_range_cm'] = float(np.trapezoid(1 / values[mask], energies[mask]))
            item[f'{name}_shortening_mm'] = float(10 * np.trapezoid(
                1 / baseline[mask] - 1 / values[mask], energies[mask]))
        bands.append(item)
    metadata['energy_bands'] = bands
    for name in controls:
        metadata[f'{name}_CSDA_1_230_cm'] = sum(b[f'{name}_range_cm'] for b in bands)
        metadata[f'{name}_shortening_mm'] = sum(b[f'{name}_shortening_mm'] for b in bands)
    (OUT / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
