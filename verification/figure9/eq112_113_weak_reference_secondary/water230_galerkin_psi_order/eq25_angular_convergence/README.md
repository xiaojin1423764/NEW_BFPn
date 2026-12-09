# Water230: Eq.(25) angular Cauchy errors and effective order

The paper tests depth/energy refinement in Eq.(25). Here the same integrated-moment error norm is applied to angular grids 11/21/41. All 2000 depths and 500 energy groups are used.

E_l(N,M) = 0.02 * (259/500) * sum_{s,g} |Psi_l(N,s,g) - Psi_l(M,s,g)|.

Psi is integrated over dy dz du dv before taking the absolute difference, with no angular Jacobian, clipping or peak normalization.

Actual angular steps are h11=2/12, h21=2/22 and h41=2/42. They are not exact factor-two refinements. Order is obtained by solving

E(11,21)/E(21,41) = (h11^p - h21^p)/(h21^p - h41^p).

| Component | E(11,21) | E(21,41) | Ratio | Effective p |
| --- | ---: | ---: | ---: | ---: |
| psi1 | 0.497459358015 | 0.521095463371 | 0.95464151 | 0.02913275 |
| psi2 | 0.0479999289234 | 0.0225774422335 | 2.1260127 | 1.31312637 |

This is an observed order of the integrated angular Cauchy differences, not a verified depth/energy order and not a full phase-space norm. Three grids do not establish an asymptotic power law. A nonpositive fitted p is not evidence of convergence.

Outputs: eq25_errors_and_order.csv (depth windows), eq25_error_by_depth.csv (all depth points), summary.json (formula, assumptions, hashes), and PDF/PNG plots.
