# Water230 peak refinement audit

Read-only analysis of existing full-metric psi/dose runs; no dose formula or inputs changed.
Solver point values are reconstructed piecewise linearly; exact integrals of that reconstruction are used for all windows and bin averages. No extrapolation.
FLUKA 0.01 cm bin averages are converted by 1000*rho (water rho=1); 0.08 cm averages aggregate eight original bins.
Common comparison domain [0.08,40] cm avoids missing solver entrance states. Fixed peak window [30,35], plateau [0.5,6] cm.
Subcell rebinning cannot recover unresolved structure on coarse solver grids; 0.08 cm bins provide a common width no smaller than any solver depth step.
FWHM and distal width use native linear crossing interpolation; no depth alignment.
primary_T_residual is continuous minus stopping, not an independently tallied straggling operator. Secondary material is not split into its operators in saved outputs.
Source energy is a separate diagnostic, excluded from total and component sums. No full energy closure is claimed.

| Direction | Nx | Ng | Angle | Peak | Plateau mean | Area 30-35 | FWHM (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| depth | 1000 | 500 | 11 | 20.75267435 | 5.50413919 | 50.68834978 | 33.958877 |
| depth | 2000 | 500 | 11 | 20.88237154 | 5.50414633 | 50.80962817 | 33.393061 |
| depth | 4000 | 500 | 11 | 20.91775608 | 5.50414840 | 50.83736105 | 33.240219 |
| energy | 500 | 500 | 11 | 20.47832521 | 5.50412407 | 50.77515519 | 35.476357 |
| energy | 500 | 1000 | 11 | 20.54893224 | 5.50432029 | 50.86169092 | 35.158513 |
| energy | 500 | 2000 | 11 | 20.57725698 | 5.50432108 | 50.92483088 | 35.050690 |
| angle | 2000 | 500 | 11 | 20.88237154 | 5.50414633 | 50.80962817 | 33.393061 |
| angle | 2000 | 500 | 21 | 21.48433761 | 5.50414995 | 51.71481864 | 32.432103 |
| angle | 2000 | 500 | 41 | 21.73880895 | 5.50415108 | 52.02413276 | 31.852733 |

Artifacts: peak_refinement.pdf, peak_metrics.csv, bin_metrics.csv, components.csv, coarse_fine_changes.csv, summary.json.

Reproduce: `verification/figure9/venv/bin/python verification/figure9/analyze_water230_peak_refinement.py`

## Coarse-to-fine total changes

| Direction | Peak change (%) | Plateau mean change (%) | Peak-window area change (%) | FWHM change (%) | Stopping share of fixed-position peak increment (%) |
|---|---:|---:|---:|---:|---:|
| depth | 0.795472 | 0.000167 | 0.293975 | -2.116259 | 94.750961 |
| energy | 0.483105 | 0.003579 | 0.294781 | -1.199859 | 93.970972 |
| angle | 4.101246 | 0.000086 | 2.390304 | -4.612722 | 93.925064 |

## Interpretation

All sequences have essentially unchanged raw plateau dose, rising peaks and decreasing FWHM. The integrals here are reconstructed from post-Strang endpoint diagnostic curves, not accumulated CN-stage energy removal. Their increase alone cannot establish added deposited energy.
The subsequent ../discrete_energy_ledger/ audit measures the actual CN substeps: for depth Nx1000->2000, material-removal area over 30-35 cm changes only 50.83424988->50.83467129 MeV, while whole-domain material removal is nearly invariant. That stage ledger supersedes an interpretation of endpoint-curve area growth as increased CN energy deposition.
At the finest total-peak position, primary stopping accounts for about 94-95% of the coarse-to-fine total increment. This identifies the changing score component, not whether its cause is the fluence, stopping table, low-energy treatment or operator discretization.
Matching 0.01 cm and 0.08 cm depth bins preserves the increasing normalized MAE trend. Binning alone does not explain the discrepancy. Coarse-grid subcell averaging remains reconstruction dependent.
Peak-normalization denominator effects are independently documented in ../normalization_energy_audit/normalization_change_decomposition.csv. Those effects explain the plateau trend, not the absolute dose discrepancy.
A next discriminating diagnostic is the energy-resolved primary stopping contribution at matched peak depths, including low-energy boundary flux separately. Existing depth-integrated coefficient moments cannot reconstruct that weighted local score.
