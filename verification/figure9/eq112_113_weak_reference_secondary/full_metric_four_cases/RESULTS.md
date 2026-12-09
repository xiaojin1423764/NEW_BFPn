# Full-metric PCG versus sine Galerkin: four cases

Both methods use material-specific FLUKA S(E), 2000/500/11, lateral 14x14, and the original full angular operator.
MAE/RMSE use 0-10 cm for water100/bone100, 0-40 cm for water230 and 0-25 cm for bone230; pp means percentage points.

| Case | Component | R80 error PCG / Galerkin (mm) | RMSE PCG / Galerkin (pp) | Lower RMSE |
|---|---|---:|---:|---|
| water100 | primary | +0.071 / +0.046 | 1.201 / 1.461 | pcg |
| water100 | total | +0.050 / +0.019 | 0.731 / 0.704 | galerkin |
| water230 | primary | +0.373 / +0.050 | 1.551 / 1.198 | galerkin |
| water230 | total | +0.097 / -0.308 | 0.921 / 1.433 | pcg |
| bone100 | primary | +0.040 / +0.017 | 0.772 / 1.054 | pcg |
| bone100 | total | +0.019 / -0.003 | 0.512 / 0.561 | pcg |
| bone230 | primary | +0.184 / -0.143 | 1.096 / 2.166 | pcg |
| bone230 | total | -0.002 / -0.344 | 1.368 / 2.668 | pcg |

See summary.json outcomes for metric-by-metric winners; a single metric does not determine an overall winner.
Angular spatial discretization and substep integration both differ. These are FLUKA agreement comparisons, not a convergence proof.
Raw negative tails are retained in outputs and reported in comparison_metrics.csv; clipping occurs only for the displayed normalized curves.
The previous 41x41 small-angle job remains paused.
