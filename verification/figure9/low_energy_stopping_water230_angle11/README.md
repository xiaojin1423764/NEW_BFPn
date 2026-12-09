# Water230: low-energy stopping control, 11x11 angles

Full 2000-step runs, dx=0.02 cm, 500 groups over [1,260] MeV, 14x14 lateral cells.
The baseline diagnostic replay is checked against the locked PCG baseline in every dose-audit column and both unweighted energy moments.

## Method

Record primary and secondary P1 coefficients integrated with q^-1 dy dz du dv. Reconstruct the stopping score as integral S_h psi_h plus Emin*S(Emin)*psi_h(Emin+) using the numerical outflow trace.
Same-state rescoring uses exact integrals of the original fine stopping table against the same P1 psi; it changes no transported state or boundary flux.
The second full run corrects only the stopping weak volume integral below 10 MeV in both CN transport and dose, with the same energy-face S and numerical flux. All other operators and grids are fixed.

Baseline stopping reconstruction maximum absolute error: 1.49214e-13.
Corrected-transport stopping reconstruction maximum absolute error: 1.49214e-13.

## Measurements

Primary is continuous score; total includes primary+secondary material scores. Curves are clipped at zero and independently peak normalized for FLUKA MAE/RMSE; depth interval is 0-40 cm, no shifts.

| Variant | Component | Raw peak change (%) | Max normalized change (pp) | FLUKA MAE (pp) | FLUKA RMSE (pp) |
|---|---|---:|---:|---:|---:|
| baseline | primary | +0.000000 | 0.000000 | 1.344872 | 1.551306 |
| same_psi_fine_S_below2 | primary | -0.040052 | 0.030172 | 1.334668 | 1.539622 |
| same_psi_fine_S_below5 | primary | -0.061722 | 0.045486 | 1.329167 | 1.533349 |
| same_psi_fine_S_below10 | primary | -0.070138 | 0.049899 | 1.327066 | 1.530989 |
| same_psi_fine_S_below260 | primary | -0.077590 | 0.050174 | 1.325417 | 1.529298 |
| fine_S_below10_transport | primary | -0.002213 | 0.006620 | 1.344489 | 1.551051 |
| baseline | total | +0.000000 | 0.000000 | 0.741452 | 0.920582 |
| same_psi_fine_S_below2 | total | -0.038735 | 0.030075 | 0.733444 | 0.912220 |
| same_psi_fine_S_below5 | total | -0.059676 | 0.045374 | 0.729139 | 0.907769 |
| same_psi_fine_S_below10 | total | -0.067792 | 0.049836 | 0.727498 | 0.906095 |
| same_psi_fine_S_below260 | total | -0.075087 | 0.049674 | 0.726057 | 0.904685 |
| fine_S_below10_transport | total | -0.002026 | 0.006345 | 0.741169 | 0.920369 |

## Interpretation

Same-state rescoring changes total FLUKA MAE by -0.013954 pp. Consistently correcting both transport and score changes it by -0.000283 pp; the transported-state response offsets most of the direct rescoring effect.
The consistent control changes total raw peak by -0.002026% and changes the normalized curve by at most 0.006345 pp. At 11x11 this does not support the low-energy S volume approximation as a major source of the FLUKA disagreement.

This is a low-energy coefficient integration control, not a full energy/depth convergence study. It does not validate the physical source, T or Emin boundary model.

## Reproduce

```bash
verification/figure9/venv/bin/python verification/figure9/run_low_energy_stopping_audit.py --output /path/to/new/output
verification/figure9/venv/bin/python verification/figure9/analyze_low_energy_stopping_audit.py --output /path/to/new/output
```
