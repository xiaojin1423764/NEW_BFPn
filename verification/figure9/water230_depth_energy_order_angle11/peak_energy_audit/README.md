# Water230 energy-resolved stopping peak audit

Physical primary moments integrate q^-1 psi over transverse and angular coordinates. All transport operators and physical inputs unchanged.
Stopping = integral S_h(E) psi_h(E) dE + Emin*S(Emin)*psi_h(Emin+). Cutoff shown separately, not hidden in the first energy band.
Energy bands use exact Gauss integration split at both P1 energy grids and band endpoints. Band volumes are physical stopping-volume contributions, not individual DG cell energy-operator moments.
Matched depths use linear interpolation of physical moments. Depth 32.56 cm is a native node on every grid. No peak alignment or amplitude normalization.
P1 states are signed, with no positivity clipping. A negative signed spectral variance is recorded as such and its standard deviation is left undefined; spectral moments are diagnostics, not probability guarantees.
Energy delta is exactly decomposed along coarse state/coarse S -> fine state/coarse S -> fine state/fine S. Attribution depends on this stated order; the total difference does not.
Depth pair 1000->2000 at Ng500; energy pair 500->1000 at Nx500. Angle11 throughout. No angular refinement inference from these captures.
Reconstruction validates saved stopping scores over all depths; diagnostic replay dose columns and PCG residuals checked in each run status.

## Fixed depth 32.56 cm

| Direction | Band / term | Coarse | Fine | Delta | State delta | S representation delta |
|---|---|---:|---:|---:|---:|---:|
| depth | 1-2MeV | 0.420350201 | 0.431233166 | 0.0108829644 | 0.0108829644 | 0 |
| depth | 2-5MeV | 1.32026104 | 1.34899985 | 0.0287388059 | 0.0287388059 | 0 |
| depth | 5-10MeV | 2.45969549 | 2.50560082 | 0.0459053263 | 0.0459053263 | 0 |
| depth | 10-20MeV | 6.20011803 | 6.2579767 | 0.0578586628 | 0.0578586628 | 0 |
| depth | 20-50MeV | 7.33490893 | 7.26774769 | -0.0671612407 | -0.0671612407 | 0 |
| depth | 50-100MeV | 0.000168432314 | 4.64856201e-05 | -0.000121946694 | -0.000121946694 | 0 |
| depth | 100-260MeV | 3.15462964e-21 | 5.11182464e-22 | -2.64344717e-21 | -2.64344717e-21 | 0 |
| depth | cutoff_1MeV | 0.386179757 | 0.423995112 | 0.0378153551 | 0.0378153551 | 0 |
| energy | 1-2MeV | 0.409015165 | 0.403780824 | -0.00523434081 | -0.000414536224 | -0.00481980459 |
| energy | 2-5MeV | 1.2245817 | 1.19981511 | -0.0247665934 | -0.0222260692 | -0.00254052426 |
| energy | 5-10MeV | 2.29376198 | 2.26062226 | -0.0331397283 | -0.0321441151 | -0.000995613148 |
| energy | 10-20MeV | 5.93748875 | 5.98066095 | 0.0431721981 | 0.0438751614 | -0.000702963313 |
| energy | 20-50MeV | 7.5892035 | 7.65561438 | 0.0664108754 | 0.0667032474 | -0.000292371939 |
| energy | 50-100MeV | 0.00121831434 | -2.82394562e-05 | -0.0012465538 | -0.00124655405 | 2.55251812e-10 |
| energy | 100-260MeV | 1.62061199e-18 | -1.49024272e-26 | -1.620612e-18 | -1.620612e-18 | 4.45136043e-32 |
| energy | cutoff_1MeV | 0.387604457 | 0.410647022 | 0.0230425649 | 0.0230425649 | 0 |

## Attribution at 32.56 cm

| Direction | Total stopping increment | 1-10 MeV volume increment | 10-20 MeV increment | 20-50 MeV increment | Cutoff increment | State increment | S representation increment |
|---|---:|---:|---:|---:|---:|---:|---:|
| depth | 0.113917927 | 0.0855270966 | 0.0578586628 | -0.0671612407 | 0.0378153551 | 0.113917927 | 0 |
| energy | 0.0682384221 | -0.0631406625 | 0.0431721981 | 0.0664108754 | 0.0230425649 | 0.0775896991 | -0.00935127699 |

Artifacts: peak_energy.pdf, energy_bands.csv, energy_band_changes.csv, reconstruction_validation.csv, summary.json.

Reproduce: `verification/figure9/venv/bin/python verification/figure9/run_peak_energy_capture.py` then `verification/figure9/venv/bin/python verification/figure9/analyze_peak_energy_capture.py`.

## Interpretation

At the fixed native node 32.56 cm, depth refinement increases the 1-20 MeV volume contributions and decreases the 20-50 MeV contribution. Energy refinement instead decreases 1-10 MeV volume contributions and increases 10-50 MeV contributions. Peak growth therefore does not have a universal explanation in terms of increasing lowest-energy fluence.
For energy refinement at that node, the state-change term is +0.0775896991, while changing S representation on the fine state gives -0.00935127699. Their sum is +0.0682384221. Direct refinement of the stopping score coefficient opposes, rather than explains, the rising score in this comparison.
The 1 MeV cutoff increment is +0.0378153551 for depth refinement and +0.0230425649 for energy refinement, about one third of each net stopping increment. This identifies boundary outflow as a sensitive part of the score; it does not prove the cutoff model is wrong.
The exact reconstructed stopping score agrees with the GPU output to below 1.6e-13 over all saved depths. This validates the score/moment reconstruction, not agreement with FLUKA local deposition or the physical boundary model.
Distal 34 cm signed P1 spectra have negative signed variances, and the Nx500 cases have negative integrated primary fluence there. These are nonpositive numerical tail states; no clipping was used in this audit. They merit separate transport/positivity investigation, but do not establish the cause of the positive peak increment at 32.56 cm.
A focused next control is varying Emin with comparable energy resolution and consistent residual-energy deposition, and separating changes in propagated states from score-only changes. No Emin modification has been performed here.
