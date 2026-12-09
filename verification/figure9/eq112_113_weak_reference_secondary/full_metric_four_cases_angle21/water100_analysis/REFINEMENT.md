# 11x11 to 21x21 angular refinement

| Case | Component | Method | RMSE 11 / 21 (pp) | Decreased |
|---|---|---|---:|---|
| water100 | primary | pcg | 1.201 / 1.325 | False |
| water100 | primary | galerkin | 1.461 / 1.423 | True |
| water100 | total | pcg | 0.731 / 0.730 | True |
| water100 | total | galerkin | 0.704 / 0.620 | True |

All intervals include the Bragg peak: water100/bone100 0-10 cm, water230 0-40 cm, bone230 0-25 cm.
FLUKA agreement need not improve monotonically with angular refinement. Two grids do not establish convergence order or error to exact PDE.
