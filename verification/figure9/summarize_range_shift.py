"""Summarize the bone230 range isolation experiments without mixing dose scores."""
import json
from pathlib import Path

import numpy as np

from run_sine_galerkin_bone230 import BASE, REF, normalized

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'range_shift_diagnostic'


def r80(x, raw):
    y = normalized(raw)
    for i in range(int(np.argmax(y)), len(y) - 1):
        if y[i] >= .8 >= y[i + 1] and y[i] != y[i + 1]:
            return float(x[i] + (.8 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    raise ValueError('No distal R80 crossing')


def main():
    reference = np.loadtxt(REF / 'idd_primary_output.txt')
    reference_r80 = r80(reference[:, 0], reference[:, 1])
    continuous = []
    for angle in (11, 21):
        path = BASE / f'centered_fd_bone230/angle{angle}/full/dose_components_audit.csv'
        d = np.genfromtxt(path, delimiter=',', names=True)
        value = r80(d['depth_cm'], d['primary_continuous'])
        continuous.append({'name': f'Full FD + DST-I {angle}x{angle}',
                           'r80_cm': value, 'delta_fluka_mm': 10 * (value - reference_r80),
                           'source': str(path)})
    independent = {}
    for ng, excitation in ((64000, None), (128000, None), (64000, 101.96)):
        folder = ROOT / 'independent_energy_reference/bone_230'
        if excitation is not None:
            folder /= f'I{excitation:g}'
        path = folder / f'ng{ng}_dx0.01.csv'
        d = np.genfromtxt(path, delimiter=',', names=True)
        value = r80(d['depth_cm'], d['dose_eq112'] - d['catastrophic_loss'])
        name = f'Independent FV Ng{ng}' + (f', I={excitation:g} eV' if excitation else '')
        continuous.append({'name': name, 'r80_cm': value,
                           'delta_fluka_mm': 10 * (value - reference_r80), 'source': str(path)})
        independent[(ng, excitation)] = r80(d['depth_cm'], d['dose_eq112'])

    discrete = []
    for ng, nx in ((500, 2000), (1000, 2000), (2000, 2000), (2000, 4000)):
        path = OUT / f'bone230_energy_only_ng{ng}_nx{nx}/idd_output.txt'
        assert json.loads((path.parent / 'status.json').read_text())['complete']
        d = np.loadtxt(path)
        value = r80(d[:, 0], d[:, 1])
        discrete.append({'ng': ng, 'nx': nx, 'r80_eq112_cm': value,
                         'delta_fine_fv_mm': 10 * (value - independent[(128000, None)]),
                         'source': str(path)})
    result = {
        'fluka_primary_r80_cm': reference_r80,
        'fluka_source': str(REF / 'idd_primary_output.txt'),
        'continuous_primary_comparison': continuous,
        'energy_only_eq112_discretization': discrete,
        'conventions': [
            'Continuous primary comparison excludes catastrophic-loss scoring in every calculated curve.',
            'DG/FV discretization comparison includes catastrophic-loss scoring in both methods (Eq112).',
            'Negative values clipped to zero; curves independently normalized to their own peaks.',
            'FV excitation diagnostic changes S only; same T, loss table and initial energy spectrum.',
            'Energy-only calculations omit angular evolution, transverse transport and secondary production.',
            'FV truncates at 25 cm; GPU at 40 cm. Both extend past the distal falloff.',
        ],
    }
    (OUT / 'range_shift_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = [
        '# Bone230 range-shift isolation', '',
        f'FLUKA primary R80: {reference_r80:.6f} cm.', '',
        '## Continuous primary (catastrophic-loss dose omitted)', '',
        '| Calculation | R80 / cm | Difference from FLUKA / mm |',
        '|---|---:|---:|',
    ]
    lines += [f"| {r['name']} | {r['r80_cm']:.6f} | {r['delta_fluka_mm']:+.6f} |" for r in continuous]
    lines += ['', '## Energy discretization (Eq112 scoring in both DG and FV)', '',
              '| DG Ng | Depth steps | R80 / cm | Difference from fine FV / mm |', '|---:|---:|---:|---:|']
    lines += [f"| {r['ng']} | {r['nx']} | {r['r80_eq112_cm']:.6f} | {r['delta_fine_fv_mm']:+.6f} |" for r in discrete]
    lines += [
        '', 'Fine FV Eq112 R80: ' + f'{independent[(128000, None)]:.6f} cm.', '',
        '## Interpretation', '',
        'The long range persists in an independent, refined energy-only calculation. '
        'The observed DG energy/depth discretization errors are much smaller than the full-run range shift. '
        'This directs the next investigation toward physical coefficients and the energy-loss model.', '',
        'The element Bethe mixture has effective I=105.899058 eV and weighted Z/A=0.519494390. '
        'FLUKA reports I=101.96 eV and weighted Z/A=0.51890 in '
        '`BFPn_GPU/fluka_inputs/paper_homogeneous/bone_230/paper_bone_230001.out:653`. '
        'Density (1.757 g/cm3) and elemental mass fractions agree between the inputs.', '',
        'Changing only S to use the FLUKA effective excitation energy shortens continuous-primary R80 '
        f"by {10 * (continuous[2]['r80_cm'] - continuous[4]['r80_cm']):.6f} mm. "
        'This is a partial explanation, not a validated replacement for FLUKA stopping power. '
        'FLUKA also includes Barkas/Bloch/Mott/nuclear stopping treatments and its own energy-loss fluctuations. '
        'Their contributions have not been quantified here.', '',
        'Next: obtain FLUKA unrestricted mean proton stopping power for the same PBONE material; '
        'compare S(E) and cumulative integrals of 1/S over energy bands. '
        'Then run one energy-only control with that stopping table and unchanged T/loss, '
        'followed by a separate energy-straggling control if a residual remains.', '',
        '## Conventions and reproduction', '',
    ]
    lines += ['- ' + item for item in result['conventions']]
    lines += ['', 'Run from the repository root:', '', '```bash',
              'verification/figure9/venv/bin/python verification/figure9/diagnose_bone_range.py',
              'verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 64000 --dx 0.01 --length 25',
              'verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 128000 --dx 0.01 --length 25',
              'verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 64000 --dx 0.01 --length 25 --stopping-excitation-ev 101.96',
              'verification/figure9/venv/bin/python verification/figure9/summarize_range_shift.py', '```', '']
    report = OUT / 'README.md'
    report.write_text('\n'.join(lines))
    print(report)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
