# Bone230 PCG: Eq.(25) angular Cauchy errors and effective order

The paper tests depth/energy refinement in Eq.(25). Here the same integrated-moment error norm is applied to angular grids 11/21/41. All 2000 depths and 500 energy groups are used.

E_l(N,M) = 0.02 * (259/500) * sum_{s,g} |Psi_l(N,s,g) - Psi_l(M,s,g)|.

Psi is integrated over dy dz du dv before taking the absolute difference, with no angular Jacobian, clipping or peak normalization.

Actual angular steps are h11=2/12, h21=2/22 and h41=2/42. They are not exact factor-two refinements. Order is obtained by solving

E(11,21)/E(21,41) = (h11^p - h21^p)/(h21^p - h41^p).

| Component | E(11,21) | E(21,41) | Ratio | Effective p |
| --- | ---: | ---: | ---: | ---: |
| psi1 | 0.229846743141 | 0.0816505199932 | 2.8150065 | 1.76584122 |
| psi2 | 0.0265243423395 | 0.00928260937016 | 2.8574231 | 1.78999579 |

This is an observed order of the integrated angular Cauchy differences, not a verified depth/energy order and not a full phase-space norm. Three grids do not establish an asymptotic power law. A nonpositive fitted p is not evidence of convergence.

Outputs: eq25_errors_and_order.csv (depth windows), eq25_error_by_depth.csv (all depth points), summary.json (formula, assumptions, hashes), and PDF/PNG plots.

Paper-style log-log slopes are also recorded; these differ from Richardson orders for unequal refinement ratios.
