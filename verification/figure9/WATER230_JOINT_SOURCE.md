# Water230 joint secondary birth source

This replay isolates the source of secondary protons on the 40 cm Water230 grid
(2000 depth steps, 14×14 transverse intervals, 500 energy groups and 11×11
angles). It replaces the empirical production rate and separate secondary
energy and angle laws with a joint kernel from the same three FLUKA runs that
were used for the energy-spectrum control. The historical baseline and that
control are unchanged. Both transport species retain the same measured `S`
and `T`, loss tables, angular diffusion, and scoring. The primary retains the
same measured elastic energy jump. No parameters are fitted to the IDD.

The sample consists of 269,842 new protons at primary FLUKA `ICODE=101`
interactions. Identity was assigned by `STUPRF` track matching and checked
against generation-2 transport starts. Elastic recoils and births from
subsequent or other particle generations are outside this source. Normalize
by the primary track length in the same incoming energy window as each birth
sample, so the kernel rate is per cm traveled. Collect outgoing energy and
relative angle together, retaining their correlation between angular annuli;
inside each annulus use uniform solid angle and azimuth. The parent window
spans nine groups (up to 4.662 MeV). Use the outgoing/incoming energy ratio to
refer each sample to the input group center.

For each incoming projected angle, rotate the annulus, retain directions with
positive forward cosine and `|u|, |v| <= 1`, and distribute probability onto
neighboring nodes. The strip between the last nodes and the chart boundary
uses the nearest interior nodes. Energies below 1 MeV are tabulated before
the angle cut. Omitted births are never assigned to retained bins. The source
matrix includes the ratio `mu_in^2 / mu_out^3` between the incident track
measure and the outgoing current measure; it does not apply another secant
factor. The source is constant in each incoming energy cell, so the odd
energy moment is zero. The GPU applies each annulus as two single-precision
matrix products, then returns a double-precision Q1 source to the unchanged
transport solve. The executable still initializes the legacy source tables;
`secondary_kernel_audit.csv` describes those unused tables in the joint run.
Use `joint_birth_ledger.csv` for the source actually injected.

The source ledger compares the host-built per-parent rates with both the
particle count and energy of the injected GPU source at each half step.
The transport independently audits the injected energy and global current
balance. The projection checks include a doubled quadrature, a double-precision
reference for several GPU test pulses, and a direct tally of the generation-2
birth directions from the FLUKA events used to build the source. That tally
checks the reconstruction; it is not an independent validation sample.

The existing total IDD is an energy removal tally. The FLUKA reference is
local energy deposition, averaged to matching 0.02 cm bins. A separate
partial-deposition diagnostic adds primary and secondary continuous scoring
and independently tallied primary-101 prompt local recoil. It omits deposition
from channels that this replay does not transport. Out-of-chart kinetic energy
and catastrophic removal are not counted as prompt deposition in that extra
curve.

From the project root, using the locked Water230 runs and lineage events:

```sh
cd verification/figure9
work=results/water230-joint-source-20261215
OPENBLAS_NUM_THREADS=1 venv/bin/python build_water230_joint_source.py \
    results/water230-source-lineage-20261215/events "$work/input"
OPENBLAS_NUM_THREADS=1 venv/bin/python run_water230_joint_source.py "$work" --build --steps 12
OPENBLAS_NUM_THREADS=1 venv/bin/python run_water230_joint_source.py "$work" --steps 2000
OPENBLAS_NUM_THREADS=1 venv/bin/python compare_water230_joint_source.py "$work"
```

Use a fresh experiment directory to replay the calculation. The run command
records the checksums of the source, inputs, and executable. The IDD curves,
metrics, and source checks are under `analysis/`; the two transport audits are
under `full/`. The FLUKA standard error in the comparison is computed from
three independent seed scores after aligning the bins of each seed.

## Completed replay

| Case | Absolute total peak (MeV/cm) | Peak center (cm) | Total MAE | Total RMSE | Other-proton component integral (MeV) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Locked baseline | 19.492 | 32.49 | 1.043 | 1.201 | 22.50 |
| Measured energy spectrum only | 17.137 | 32.53 | 0.668 | 0.752 | 7.51 |
| Joint birth source | 17.190 | 32.53 | 0.796 | 0.894 | 12.61 |
| FLUKA local deposition | 16.930 | 32.53 | — | — | 18.50 |

The last column compares model secondary removal with FLUKA other-proton
deposition, in MeV per incident proton. The joint source improves the absolute
secondary MAE from 0.275 to 0.147 MeV/cm relative to the spectrum-only control.
The total removal curve is a worse local-dose proxy than in that control;
its peak-normalized MAE/RMSE also increases, from 3.53/4.04 to 4.17/4.76
percentage points. For the partial-deposition diagnostic, those absolute
errors improve from 0.216/0.261 to 0.118/0.164 MeV/cm. The joint diagnostic
integrates to 203.81 MeV/incident vs 206.98 for full FLUKA deposition. Some
missing dose may come from wide-angle births or production channels not
transported here; this run does not measure their separate contributions.

Over the full slab the model injects 15.967 MeV/incident into the modeled
angular chart. The direct FLUKA tally of births in the same chart is 15.645,
a 2.1% difference. There is also 5.912 MeV/incident of modeled birth kinetic
energy outside the angle chart (including backward births), tracked separately
before transport. Every primary curve and the primary crossing spectra match
the locked baseline exactly. The full run took 594 seconds, and the global
CN and transport energy audit closes to 8.24e-12 MeV per incident proton.
