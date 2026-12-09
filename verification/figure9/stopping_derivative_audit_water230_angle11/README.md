# Water230 stopping derivative audit: 11x11 angles

Only the stopping term is active. The source operator and original CUDA dose kernel are extracted, not reimplemented.

Reference 1: per-cell DG coefficients from independent two-point Gauss weak integration.
Reference 2: the complete GPU score equals the Gauss integral of S_h psi_h plus the lower-energy numerical-flux energy; upper inflow is zero.
The test includes every angular node, trapezoidal transverse boundaries, non-unit density, signed states, low-energy support and large dynamic range.

Maximum local weak scaled error: 5.29323e-13.
Maximum GPU score scaled error: 1.2229e-13.
Scaled error is abs(actual-reference)/(1+abs(reference)); tolerance is 1e-10.

Both extracted functions are byte-identical to the archived reproducibility PCG source.
Negative controls passed: reversing the S-slope sign and replacing the modal energy-moment weight 1/6 by 1/3 are both rejected.

## Fixed-fluence coefficient interpolation

For each grid the same analytic Gaussian is projected onto P1. Compare S_h against the fine input table on that same projected state. This isolates coefficient interpolation, not transport or full dose error.

| Groups | Gaussian center (MeV) | Width (MeV) | Volume difference (%) |
|---:|---:|---:|---:|
| 500 | 2 | 1.5 | 1.046305 |
| 500 | 5 | 2 | 0.211394 |
| 500 | 100 | 12 | 0.000324 |
| 500 | 230 | 2 | 0.000051 |
| 1000 | 2 | 1.5 | 0.294068 |
| 1000 | 5 | 2 | 0.053065 |
| 1000 | 100 | 12 | 0.000080 |
| 1000 | 230 | 2 | 0.000013 |
| 2000 | 2 | 1.5 | 0.085367 |
| 2000 | 5 | 2 | 0.013289 |
| 2000 | 100 | 12 | 0.000020 |
| 2000 | 230 | 2 | 0.000003 |

## Conclusion and limits

No stopping-derivative sign, flux, modal-weight or global-score inconsistency was found in these checks. The first-group midpoint S_h differs from the fine table by 3.2254%.
This coefficient error is distinct from an incorrect S derivative. Full transported-state and energy/depth convergence remain untested here.

Reproduce from repository root:

```bash
verification/figure9/venv/bin/python verification/figure9/verify_stopping_derivative.py
```
