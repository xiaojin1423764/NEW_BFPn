# Bone230 range-shift isolation

FLUKA primary R80: 20.646240 cm.

## Continuous primary (catastrophic-loss dose omitted)

| Calculation | R80 / cm | Difference from FLUKA / mm |
|---|---:|---:|
| Full FD + DST-I 11x11 | 20.890076 | +2.438358 |
| Full FD + DST-I 21x21 | 20.882409 | +2.361694 |
| Independent FV Ng64000 | 20.940213 | +2.939729 |
| Independent FV Ng128000 | 20.940244 | +2.940041 |
| Independent FV Ng64000, I=101.96 eV | 20.837479 | +1.912393 |

## Energy discretization (Eq112 scoring in both DG and FV)

| DG Ng | Depth steps | R80 / cm | Difference from fine FV / mm |
|---:|---:|---:|---:|
| 500 | 2000 | 20.938583 | +0.012147 |
| 1000 | 2000 | 20.941189 | +0.038211 |
| 2000 | 2000 | 20.941743 | +0.043750 |
| 2000 | 4000 | 20.937300 | -0.000680 |

Fine FV Eq112 R80: 20.937368 cm.

## Interpretation

The long range persists in an independent, refined energy-only calculation. The observed DG energy/depth discretization errors are much smaller than the full-run range shift. This directs the next investigation toward physical coefficients and the energy-loss model.

The element Bethe mixture has effective I=105.899058 eV and weighted Z/A=0.519494390. FLUKA reports I=101.96 eV and weighted Z/A=0.51890 in `BFPn_GPU/fluka_inputs/paper_homogeneous/bone_230/paper_bone_230001.out:653`. Density (1.757 g/cm3) and elemental mass fractions agree between the inputs.

Changing only S to use the FLUKA effective excitation energy shortens continuous-primary R80 by 1.027336 mm. This is a partial explanation, not a validated replacement for FLUKA stopping power. FLUKA also includes Barkas/Bloch/Mott/nuclear stopping treatments and its own energy-loss fluctuations. Their contributions have not been quantified here.

Update: FLUKA 4-5.2 `GETLET` now supplies the unrestricted PBONE proton stopping table; see [the measured stopping audit](../fluka_unrestricted_stopping/README.md) and [diagnostic plot](../fluka_unrestricted_stopping/fluka_getlet_range_diagnostic.pdf). Substituting only this S(E) in the independent FV energy model shortens R80 by 2.341817 mm, from 20.940213 to 20.706031 cm. Relative to the archived FLUKA primary IDD (20.646240 cm), the remaining offset is +0.597912 mm. The initial +2.939729 mm offset is 79.66% explained by the stopping table difference in this one-dimensional model. The remaining offset still requires a separate check of energy-loss fluctuations and the full transport/scoring model.

## Conventions and reproduction

- Continuous primary comparison excludes catastrophic-loss scoring in every calculated curve.
- DG/FV discretization comparison includes catastrophic-loss scoring in both methods (Eq112).
- Negative values clipped to zero; curves independently normalized to their own peaks.
- FV excitation diagnostic changes S only; same T, loss table and initial energy spectrum.
- Energy-only calculations omit angular evolution, transverse transport and secondary production.
- FV truncates at 25 cm; GPU at 40 cm. Both extend past the distal falloff.

Run from the repository root:

```bash
verification/figure9/venv/bin/python verification/figure9/diagnose_bone_range.py
verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 64000 --dx 0.01 --length 25
verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 128000 --dx 0.01 --length 25
verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 64000 --dx 0.01 --length 25 --stopping-excitation-ev 101.96
verification/figure9/venv/bin/python verification/figure9/summarize_range_shift.py
```
