# Water230 PCG: Eq.(25) angular Cauchy errors and effective order

The paper tests depth/energy refinement in Eq.(25). Here the same integrated-moment error norm is applied to angular grids 11/21/41. All 2000 depths and 500 energy groups are used.

E_l(N,M) = 0.02 * (259/500) * sum_{s,g} |Psi_l(N,s,g) - Psi_l(M,s,g)|.

Psi is integrated over dy dz du dv before taking the absolute difference, with no angular Jacobian, clipping or peak normalization.

Actual angular steps are h11=2/12, h21=2/22 and h41=2/42. They are not exact factor-two refinements. Order is obtained by solving

E(11,21)/E(21,41) = (h11^p - h21^p)/(h21^p - h41^p).

| Component | E(11,21) | E(21,41) | Ratio | Effective p |
| --- | ---: | ---: | ---: | ---: |
| psi1 | 0.314459563354 | 0.107684874031 | 2.9201832 | 1.82509159 |
| psi2 | 0.0330518719405 | 0.0118029829522 | 2.8002982 | 1.75738120 |

This is an observed order of the integrated angular Cauchy differences, not a verified depth/energy order and not a full phase-space norm. Three grids do not establish an asymptotic power law. A nonpositive fitted p is not evidence of convergence.

Outputs: eq25_errors_and_order.csv (depth windows), eq25_error_by_depth.csv (all depth points), summary.json (formula, assumptions, hashes), and PDF/PNG plots.

All three runs use Q1 full-metric angular discretization with CN stepping, Jacobi PCG tolerance 1e-10, and max 200 iterations. The 21-grid history reuses the previous complete run; its moment hash is verified. The optimized 11/21 prefixes were compared against the original solver before production.
