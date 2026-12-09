# Water230 PCG11: depth and energy self-convergence

Primary+secondary integrated DG coefficients; no clipping, normalization or angular Jacobian. Full depth domain 0-40 cm, energy domain 1-260 MeV, lateral grid 14x14.

- Depth: Nx=1000/2000/4000, Ng=500. Compare at the same 1000 coarse depth nodes.
- Energy: Nx=500, Ng=500/1000/2000. Restrict all three solutions exactly to the same 500-cell P1 energy basis.

Errors use the same common-grid quadrature and same modal basis for both adjacent differences. Effective order is log2(E_coarse,medium/E_medium,fine).

| Refined direction | Coefficient | E(coarse,medium) | E(medium,fine) | Ratio | Effective p |
|---|---|---:|---:|---:|---:|
| depth | psi1 | 0.306413175485 | 0.076597588747 | 4.0003 | 2.000107 |
| depth | psi2 | 0.0639874731624 | 0.0159932726189 | 4.0009 | 2.000324 |
| energy | psi1 | 1.00117513094 | 0.166508461929 | 6.01276 | 2.588027 |
| energy | psi2 | 0.291807000764 | 0.0495065282995 | 5.89431 | 2.559324 |

## Energy-grid mapping

Psi2 is a slope coefficient in local xi=2(E-Eg)/dE. It must not be compared by cell index across energy grids. Exact L2 restriction maps both coefficients into the same coarse basis, including the mean-difference contribution to the slope.
Restriction: mean=(left.mean+right.mean)/2; slope=3*(right.mean-left.mean)/4+(left.slope+right.slope)/4. Affine reproduction and independent Gauss integration checks passed.

Supplementary pairwise-coarse-grid results are in summary.json. In that energy norm the psi2 basis changes between the two pairs, so the apparent order can differ from the fixed-basis main result.

## Limits

- Integrated moments, not full phase-space error; cancellations precede absolute value.
- Three levels provide effective self-convergence orders, not proof of asymptotic convergence or agreement with FLUKA.
- Energy refinement uses the original solver table-resampling and source-discretization rules; these are included in measured energy order.
- Common-grid restriction suppresses differences unresolved on 500 cells. Pairwise psi2 basis changes with cell width, so its apparent energy order is not directly comparable.
- Other grids remain finite; energy tests have dx=0.08 cm, depth tests have 500 energy groups.

All original input tables and binary hashes are checked. Each run validates finite moment histories, coordinate alignment, stopping faces and independent true PCG residuals. The Nx2000/Ng500 baseline is reused without mutation.

## Reproduce

```bash
verification/figure9/venv/bin/python verification/figure9/run_water230_depth_energy_order.py --output /path/to/new/output
```
