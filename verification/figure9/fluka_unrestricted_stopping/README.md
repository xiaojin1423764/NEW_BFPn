# FLUKA PBONE unrestricted proton stopping

FLUKA 4-5.2 was downloaded through CERN Guest Access as
`/home/xiaojin/Downloads/fluka-4-5.2.x86-Linux-gfor9.tgz`
(SHA-256 `651324610be0c724a89f35efeacc91804d7a9b9064d61fe81c3f439677a773dc`).
The extracted installation is `/home/xiaojin/Downloads/fluka4-5.2`.

`mgdraw_getlet.f` evaluates FLUKA's `GETLET` for protons at 1001 energies
from 1 to 260 MeV. The zero delta-ray threshold argument requests unrestricted
stopping. `GETLET` returns keV/(um g/cm3); multiplying by `10 * 1.757`
converts to MeV/cm for PBONE. The new run output confirms material index 28
is PBONE, density 1.757 g/cm3, I=101.96 eV and Z/A=0.51890. The source CSV
is `paper_bone_230_primary_stopping001_PBONE_GETLET.csv` (SHA-256
`0552e6e643a3bfca794621b90fdb1c8bfb84a5e332907b1eac31665929d859d1`).

## Range result

The independent FV energy calculation uses Ng=64000, dx=0.01 cm and 25 cm
length. Replacing only S(E) with the exported table gives:

| Curve | Distal primary R80 / cm | Difference from FLUKA IDD / mm |
|---|---:|---:|
| Archived FLUKA primary IDD | 20.646240 | 0 |
| FV with original S(E) | 20.940213 | +2.939729 |
| FV with FLUKA GETLET S(E) | 20.706031 | +0.597912 |

The measured S(E) difference shortens FV R80 by **2.341817 mm**, resolving
79.66% of its initial offset from the archived FLUKA IDD. The 1–230 MeV
CSDA range difference from the two stopping tables is 2.333730 mm; energy
band contributions are in `csda_energy_bands.csv`. `summary.json` records
the source hashes, comparison convention and exact values.

The [full primary IDD](full_primary_idd_fluka_stopping.pdf) shows all three
curves over 0–25 cm, with a second panel for the Bragg peak and distal edge.
Each curve is clipped at zero and independently normalized to its own peak.

The peak-normalized primary IDD errors against the archived FLUKA curve are
in percentage points. The reference is interpolated to FV depth nodes:

| FV stopping input | 0–6 cm MAE | 0–6 cm RMSE | 0–25 cm MAE | 0–25 cm RMSE |
|---|---:|---:|---:|---:|
| Original S(E) | 2.240 | 2.246 | 3.907 | 7.820 |
| FLUKA GETLET S(E) | 2.414 | 2.419 | 2.456 | 2.948 |

The stopping substitution improves the full-depth score because it corrects
most of the distal range shift. The entrance plateau score rises slightly;
substituting S(E) alone does not correct the plateau amplitude or shape.

The archived FLUKA IDD uses the same FLUKA release and PBONE parameters.
The FV comparison omits angular evolution, transverse transport and
secondary production. Only S(E) changes; T(E), loss and the incoming energy
spectrum stay fixed. These results do not identify the cause of the remaining
0.598 mm or directly measure the effect in the full Figure 9 solver.

## Reproduction

The input is a one-history copy of the earlier stopping audit input at
`BFPn_GPU/fluka_inputs/stopping_audit/paper_bone_230_primary_stopping.inp`.
Run from the repository root:

```bash
FLUKA_DIR=/home/xiaojin/Downloads/fluka4-5.2
$FLUKA_DIR/bin/fff verification/figure9/fluka_unrestricted_stopping/mgdraw_getlet.f
$FLUKA_DIR/bin/lfluka -o $FLUKA_DIR/bin/fluka_getlet verification/figure9/fluka_unrestricted_stopping/mgdraw_getlet.o
cd verification/figure9/fluka_unrestricted_stopping
$FLUKA_DIR/bin/rfluka -e $FLUKA_DIR/bin/fluka_getlet -M 1 paper_bone_230_primary_stopping.inp
cd ../../..
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/build_log_stopping_diagnostic.py
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 64000 --dx 0.01 --length 25
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/independent_energy_reference.py --material bone --ng 64000 --dx 0.01 --length 25 --stopping-table verification/figure9/fluka_unrestricted_stopping/paper_bone_230_primary_stopping001_PBONE_GETLET.csv
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/fluka_unrestricted_stopping/analyze_getlet.py
```

The `fff` command leaves a compiled `mgdraw_getlet.o` beside the source;
the custom executable and object can be moved into the FLUKA installation
after linking. The archived input, FLUKA output and GETLET CSV remain here
for review. The resulting FV curve is saved under
`independent_energy_reference/bone_230/paper_bone_230_primary_stopping001_PBONE_GETLET/`.

The FLUKA forum documents the `GETLET` arguments and units in topics 2545
(`Definition Function GETLET`) and 8360 (`Question on DELTARAY + PRINT output
and stopping power vs. proton energy`). The latter clarifies that the printed
DELTARAY table is restricted when delta rays are produced.
