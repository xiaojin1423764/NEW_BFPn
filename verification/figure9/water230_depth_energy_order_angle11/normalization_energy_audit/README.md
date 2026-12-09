# Water230: absolute dose, normalization and energy accounting

Unit conversion only; no physical inputs, solver output or dose formula changed.

## Absolute reference

| Component | Deposited energy (MeV/incident proton) | Peak (MeV/cm/incident proton) |
|---|---:|---:|
| primary_beampart | 184.465347 | 16.718720 |
| rest_total_minus_primary | 22.480708 | 0.859136 |
| total | 206.946056 | 16.893440 |

## Solver energy ledger

| Direction | Nx | Ng | Angle | Primary continuous | Primary catastrophic removal | Secondary | Total | Source-energy audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| depth | 1000 | 500 | 11 | 192.557590 | 35.113052 | 22.719673 | 250.390316 | 22.989484 |
| depth | 2000 | 500 | 11 | 192.744334 | 35.126509 | 22.734507 | 250.605350 | 22.993848 |
| depth | 4000 | 500 | 11 | 192.809152 | 35.133112 | 22.738384 | 250.680648 | 22.996928 |
| energy | 500 | 500 | 11 | 192.477632 | 35.085216 | 22.751898 | 250.314745 | 23.014779 |
| energy | 500 | 1000 | 11 | 192.596901 | 35.084935 | 22.686593 | 250.368429 | 22.973038 |
| energy | 500 | 2000 | 11 | 192.661664 | 35.085116 | 22.681400 | 250.428180 | 22.968811 |
| angle | 2000 | 500 | 11 | 192.744334 | 35.126509 | 22.734507 | 250.605350 | 22.993848 |
| angle | 2000 | 500 | 21 | 194.107846 | 35.211598 | 22.950200 | 252.269644 | 23.024185 |
| angle | 2000 | 500 | 41 | 194.497529 | 35.231473 | 23.012620 | 252.741621 | 23.030407 |

## Normalization comparison

| Direction | Nx | Ng | Angle | Mode | MAE (pp) | RMSE (pp) |
|---|---:|---:|---:|---|---:|---:|
| depth | 1000 | 500 | 11 | own_peaks | 0.633341 | 0.825275 |
| depth | 1000 | 500 | 11 | fixed_coarse_solver_peak | 0.633341 | 0.825275 |
| depth | 1000 | 500 | 11 | common_FLUKA_peak_absolute | 6.479584 | 7.811369 |
| depth | 2000 | 500 | 11 | own_peaks | 0.738506 | 0.916211 |
| depth | 2000 | 500 | 11 | fixed_coarse_solver_peak | 0.639411 | 0.826069 |
| depth | 2000 | 500 | 11 | common_FLUKA_peak_absolute | 6.490699 | 7.839773 |
| depth | 4000 | 500 | 11 | own_peaks | 0.768736 | 0.946906 |
| depth | 4000 | 500 | 11 | fixed_coarse_solver_peak | 0.641290 | 0.827129 |
| depth | 4000 | 500 | 11 | common_FLUKA_peak_absolute | 6.493758 | 7.847981 |
| energy | 500 | 500 | 11 | own_peaks | 0.554999 | 1.008053 |
| energy | 500 | 500 | 11 | fixed_coarse_solver_peak | 0.554999 | 1.008053 |
| energy | 500 | 500 | 11 | common_FLUKA_peak_absolute | 6.529988 | 7.868316 |
| energy | 500 | 1000 | 11 | own_peaks | 0.586022 | 1.056239 |
| energy | 500 | 1000 | 11 | fixed_coarse_solver_peak | 0.568653 | 1.078555 |
| energy | 500 | 1000 | 11 | common_FLUKA_peak_absolute | 6.530631 | 7.908451 |
| energy | 500 | 2000 | 11 | own_peaks | 0.603179 | 1.083739 |
| energy | 500 | 2000 | 11 | fixed_coarse_solver_peak | 0.574778 | 1.112633 |
| energy | 500 | 2000 | 11 | common_FLUKA_peak_absolute | 6.537086 | 7.930557 |
| angle | 2000 | 500 | 11 | own_peaks | 0.738506 | 0.916211 |
| angle | 2000 | 500 | 11 | fixed_coarse_solver_peak | 0.738506 | 0.916211 |
| angle | 2000 | 500 | 11 | common_FLUKA_peak_absolute | 6.490699 | 7.839773 |
| angle | 2000 | 500 | 21 | own_peaks | 1.297870 | 1.512601 |
| angle | 2000 | 500 | 21 | fixed_coarse_solver_peak | 0.822260 | 1.070157 |
| angle | 2000 | 500 | 21 | common_FLUKA_peak_absolute | 6.739449 | 8.346590 |
| angle | 2000 | 500 | 41 | own_peaks | 1.562309 | 1.798789 |
| angle | 2000 | 500 | 41 | fixed_coarse_solver_peak | 0.873168 | 1.186818 |
| angle | 2000 | 500 | 41 | common_FLUKA_peak_absolute | 6.811555 | 8.517249 |

## Same-psi bookkeeping diagnostics (Nx2000 Ng500 angle11)

| Score | Integrated energy (MeV) | Absolute MAE (MeV/cm) | Shape MAE (pp) | Shape RMSE (pp) |
|---|---:|---:|---:|---:|
| Eq108_plus_109 | 250.605350 | 1.096502 | 0.738506 | 0.916211 |
| total_minus_source_DIAGNOSTIC | 227.611502 | 0.561390 | 3.419261 | 4.071069 |
| primary_continuous_plus_secondary_DIAGNOSTIC | 215.478841 | 0.511048 | 4.623333 | 5.345825 |

## Transfer-energy identity

Let A_p and A_s contain stopping, straggling and catastrophic removal. The two-population equations have energy terms A_p and A_s+Q_s.

The Eq.10.8+10.9 material score is -<E,A_p+A_s>. The negative energy moment of the complete two-population energy RHS is -<E,A_p+A_s+Q_s>. Their difference is +<E,Q_s>.

Thus, when catastrophic removal is interpreted as full local deposition, energy returned to the transported system by Q_s also requires accounting. This identity motivates checking the scoring definition against FLUKA local deposition. It does not authorize changing Eq.10.8/10.9 or establish a complete discrete energy closure.

The saved source-energy audit is endpoint-centered; all boundary fluxes and endpoint source averaging must be measured consistently in a full closure. The diagnostic subtraction above reduces the absolute discrepancy but worsens peak-normalized shape agreement, so it is not a validated correction.

## Interpretation and limits

- FLUKA DOSE is GeV/g per unit incident weight. Its XY-integrated output is multiplied by 1000*rho (rho=1) for MeV/cm per incident proton. No amplitude fit is performed.
- FLUKA raw primary and reconstructed total match original fort52/fort51 USRBIN exports; total normalized column is independently verified.
- FLUKA deposited energy uses the exact sum of 4000 bin averages times 0.01 cm. Solver energy integrals use signed trapezoidal integration from its first depth node to 40 cm; the missing entrance interval is explicitly retained as a limitation.
- The fixed-coarse-solver-peak mode freezes only the solver denominator within a refinement sequence. It isolates the changing-peak effect and is not an absolute-dose match or a fitted calibration.
- All error comparisons use 500 coincident depth nodes. Raw absolute errors retain negatives. Shape modes clip negatives before normalization, matching previous reports.
- The source_energy column is an endpoint-centered source scoring diagnostic, not an independently measured material dose. Subtracting it is shown only as a bookkeeping diagnostic, not a proposed correction.
- Eq.10.8+10.9 count catastrophic removal as a material energy-removal score and then add secondary material score. FLUKA scores locally deposited energy from transported species. These definitions require an explicit transfer/escape/recoil ledger before equating them.
- No full energy conservation residual is claimed: saved integrated moments lack angular weights needed to reconstruct angular/transverse boundary energy fluxes; escaping, nuclear, higher-generation and cutoff terms are not independently available.
- FLUKA BEAMPART primary and total-minus-primary do not equal the two transport populations by definition. Comparing their partitions is diagnostic.
- All original solver runs and physical inputs are unchanged.

## Artifacts

- audit.pdf: absolute curves, normalization comparison, energy components and cumulative ledger.
- normalization_metrics.csv: raw-unit errors and shape errors under three denominator conventions.
- normalization_change_decomposition.csv: exact separation of curve changes and changing-peak terms.
- energy_ledger.csv / reference_absolute.csv / summary.json: numerical results and provenance.
