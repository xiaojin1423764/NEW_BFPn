# Full-metric PCG versus sine Galerkin: four cases

Both methods use material-specific FLUKA S(E), 2000/500/21, lateral 14x14, and the original full angular operator.
MAE/RMSE use 0-10 cm for water100/bone100, 0-40 cm for water230 and 0-25 cm for bone230; pp means percentage points.

| Case | Component | R80 error PCG / Galerkin (mm) | RMSE PCG / Galerkin (pp) | Lower RMSE |
|---|---|---:|---:|---|
| water100 | primary | +0.056 / +0.051 | 1.325 / 1.423 | pcg |
| water100 | total | +0.035 / +0.023 | 0.730 / 0.620 | galerkin |

See summary.json outcomes for metric-by-metric winners; a single metric does not determine an overall winner.
Angular spatial discretization and substep integration both differ. These are FLUKA agreement comparisons, not a convergence proof.
Raw negative tails are retained in outputs and reported in comparison_metrics.csv; clipping occurs only for the displayed normalized curves.
The previous 41x41 small-angle job was terminated at user request before these 21x21 runs.
