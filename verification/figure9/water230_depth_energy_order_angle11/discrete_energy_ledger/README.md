# Water230 discrete CN/Strang energy ledger

Longitudinal energy current is integral E*J*psi dE dy dz du dv, J=q^-3/2. Stopping volume uses J*sqrt(q)=q^-1. These are different weights for different quantities.
CN endpoint operators are evaluated independently of the block recurrence; removal includes stopping, straggling and full catastrophic loss. Source is the exact array supplied to each secondary CN solve, not the saved last-half-step source proxy.
Both Strang energy half-steps use dt_half*(rate_before+rate_after)/2. No depth trapezoidal approximation is used for the integrated CN ledger.
Cutoff energy is a subset of stopping, verified separately through the moment reconstruction; it must not be added again.
Split transport/angle energy changes are directly measured before/after each stage, not independent surface-flux calculations. The ledger validates energy solves and attributes stage changes; it does not prove physical boundary conservation.
Net removal = material removal - source injection is the modeled two-population energy-removal functional. It is not automatically the FLUKA local dose: unmodeled species, nuclear/recoil energy, escape and tally definitions still require checking.
The original --no-spatial-clipping flag is restricted to primary in the full-memory coupled lambda, despite its global help text. Secondary mean coefficients are still clipped in transport. The streaming pair path uses the flag for both populations.
A corrected isolated source can apply the flag to both populations; locked baseline source and outputs are preserved.
FLUKA comparison aggregates original 0.01 cm bin averages to each solver step width. CN scores are true step averages; endpoint scores are endpoint values assigned to bins for diagnostic comparison. No normalization or amplitude fit is used for absolute metrics.

| Case | Initial | Material removal | Source injection | Net removal | Primary transport change | Secondary transport change | Angle change | Closure residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nx1000 | 230 | 250.727041 | 23.0020587 | 227.724982 | -2.01254538 | -0.26017235 | -0.00230045075 | -2.74034268e-14 |
| nx2000 | 230 | 250.725642 | 23.0000109 | 227.725631 | -2.01209931 | -0.2616567 | -0.000613314726 | 7.20405322e-12 |
| fixed_nx1000 | 230 | 250.722937 | 23.0020587 | 227.720878 | -2.01254538 | -0.264277919 | -0.00229881855 | -6.65360995e-13 |
| fixed_nx2000 | 230 | 250.723117 | 23.0000109 | 227.723106 | -2.01209931 | -0.264183435 | -0.00061149205 | 7.03519046e-12 |

All integrated energies are MeV per incident proton. Stage changes have their measured sign (positive adds energy).

## Consistent depth integration

| Case | CN peak (step average) | CN material area 30-35 cm | CN net area 30-35 cm | Endpoint rectangle minus CN material (whole domain) |
|---|---:|---:|---:|---:|
| nx1000 | 20.8104641 | 50.8342499 | 50.4810009 | -0.24103076 |
| nx2000 | 20.8934184 | 50.8346713 | 50.4816496 | -0.0725977225 |
| fixed_nx1000 | 20.81013 | 50.8326432 | 50.4793942 | -0.241030195 |
| fixed_nx2000 | 20.8932284 | 50.8337679 | 50.4807462 | -0.0725894676 |

The near-invariant CN peak-window area on depth refinement changes the interpretation of the earlier endpoint-curve audit: much of its apparent area growth was diagnostic quadrature/splitting sampling, not an increase in actual integrated CN energy removal. Peak heights still change, so this does not establish convergence to FLUKA.

Artifacts: discrete_energy_ledger.pdf, integrated_ledger.csv, per-case step_ledger.csv and raw stage ledgers.

Reproduce: `verification/figure9/venv/bin/python verification/figure9/run_discrete_energy_ledger.py` and `verification/figure9/venv/bin/python verification/figure9/analyze_discrete_energy_ledger.py`.

## Repair and remaining discrepancy

The existing --no-spatial-clipping option now reaches both coupled populations in verification/figure9/uv-source/src/bfpm_solver.cu and the maintainable integrated CMake overlay. The isolated fixed_source reproduces the same two-line change on the locked optimized baseline with ledger diagnostics. Default clipping behavior is unchanged when the option is absent.

| Nx | Material-removal change after option fix (MeV) | CN peak change (MeV/cm) | Source-injection change (MeV) |
|---|---:|---:|---:|
| 1000 | -0.00410393666 | -0.000334128954 | 0 |
| 2000 | -0.00252491208 | -0.000189997205 | 0 |

Use cn_step_average_idd.csv material_removal for a depth-bin representation of the existing equation functional, and preserve source_transfer and net_removal_DIAGNOSTIC separately. Do not relabel net removal as validated FLUKA local deposition or add cutoff again.
The stage ledger identifies a real option bug and a scoring/transfer distinction. It does not identify a validated physical correction that makes the converged curves match FLUKA. Next, derive species-resolved collision deposition/escape from the model tables and align those definitions with FLUKA; do not tune q or normalize away the absolute discrepancy.
