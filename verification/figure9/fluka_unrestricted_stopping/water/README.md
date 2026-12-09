# Water stopping audit

The Figure 9 PDF uses the original 21x21 water runs. Their manifests have
no stopping-table override. The solver uses the elemental Bethe formula in
`weak-source/src/bfpm_solver.cu`, integer atomic masses and zero density
correction. Its effective water excitation energy is 74.4823 eV.

The one-history FLUKA 4-5.2 input copies the archived water230 material
definition exactly: PWATER, density 1 g/cm3, mass fractions H=0.1111 and
O=0.8889. Its output confirms material index 26, excitation energy 75.485 eV
and weighted Z/A=0.55469. GETLET is called with zero delta-ray threshold
at 10001 energies from 1 to 260 MeV. Its returned LET is multiplied by 10
to obtain unrestricted stopping in MeV/cm. The CSV hash is in `summary.json`.

| Quantity | 100 MeV | 230 MeV |
|---|---:|---:|
| Original S, MeV/cm | 7.301833 | 4.119734 |
| FLUKA S, MeV/cm | 7.275071 | 4.106671 |
| Original S excess | 0.368% | 0.318% |
| Original minus FLUKA CSDA range, mm | -0.323 | -1.166 |
| PDF primary R80 minus FLUKA, mm | -0.258 | -0.984 |
| PDF total R80 minus FLUKA, mm | -0.279 | -1.254 |
| FV R80 increase when replacing only S, mm | +0.315 | +1.151 |

The stopping mismatch has the direction and size needed to explain a large
part of the displayed shallow range shift. Its sign is opposite to the bone
case: original water stopping is higher than FLUKA, so replacing it makes
the range longer.

The S-only check uses the independent primary energy FV solver, 64000
energy cells and dx=0.005 cm, keeping T, loss and the incident spectrum
fixed. The continuous primary score is the energy-moment dose minus
catastrophic-loss dose. With original S, FV R80 minus FLUKA is -0.093 mm
(100 MeV) and -0.387 mm (230 MeV); with GETLET S it becomes +0.222 mm
and +0.765 mm. Thus S is not the only discrepancy. This check does not
establish how much of the full angular transport/secondary result is due
to S. In the archived full runs, changing 11x11 to 21x21 also changes
water230 primary R80 by about -0.209 mm. A full run changing only water S
would be needed to measure its exact contribution to the PDF curves.

`water_stopping_diagnostic.pdf` plots stopping, relative differences and
the primary distal curves; `range_comparison.csv` and `summary.json`
record the numerical results. The Figure 9 PDF is not modified by this audit.

Reproduce the export from the repository root:

```bash
/home/xiaojin/Downloads/fluka4-5.2/bin/fff verification/figure9/fluka_unrestricted_stopping/water/mgdraw_water_getlet.f
/home/xiaojin/Downloads/fluka4-5.2/bin/lfluka -o verification/figure9/fluka_unrestricted_stopping/water/fluka_water_getlet verification/figure9/fluka_unrestricted_stopping/water/mgdraw_water_getlet.o
cd verification/figure9/fluka_unrestricted_stopping/water
/home/xiaojin/Downloads/fluka4-5.2/bin/rfluka -e ./fluka_water_getlet -M 1 paper_water_230_stopping.inp
```

For each energy 100/230 and length 10/40, run from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material water --energy 100 --length 10 --ng 64000 --dx 0.005
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material water --energy 100 --length 10 --ng 64000 --dx 0.005 --stopping-table verification/figure9/fluka_unrestricted_stopping/water/paper_water_230_stopping001_PWATER_GETLET.csv
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/fluka_unrestricted_stopping/water/analyze_water.py
```
