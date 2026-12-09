# Bone230: full-metric sine Galerkin and FLUKA stopping

This experiment preserves the original angular differential operator:

\[
\partial_x\psi=\frac{\rho\sigma_{tr,g}}2q^{3/2}
\nabla_{\mathbf w}\cdot[\mathbf G\nabla_{\mathbf w}(\sqrt q\,\psi)],
\qquad q=1+u^2+v^2,
\quad\mathbf G=q^{-1/2}
\begin{pmatrix}1+u^2&uv\\uv&1+v^2\end{pmatrix}.
\]

No small-angle approximation, constant-metric substitution, or removal of
mixed derivatives is used. As with any discretization, finite-basis,
quadrature and splitting errors remain; an 11x11 basis is not an exact
solution of the continuous PDE.

## Discretization and state conversion

Set `chi = sqrt(q) * psi`. The weighted equation is
`q^(-2) dchi/dx = (rho*sigma_tr,g/2) div(G grad chi)`.
Expand chi in tensor-product sine functions on [-1,1]^2, with homogeneous
Dirichlet boundaries, using 11 modes in each direction. Assemble

- `M[a,b] = integral(phi_a * phi_b / q^2)`;
- `K[a,b] = integral(grad(phi_a)^T * G * grad(phi_b))`.

Both variable diagonal coefficients and both mixed G12 terms enter K.
The mass is the full weighted Galerkin mass, not a diagonal nodal mass.
Solve the symmetric generalized eigenproblem `K V = M V diag(eigenvalues)`
with `V.T M V = I`. Each energy group's finite-dimensional system is
advanced with `exp(-dx*rho*sigma_tr,g*eigenvalues/2)`. The variable metric
couples sine modes; raw DST modes do not independently diagonalize K and M.

Each split-step angular update performs
`psi nodes -> sqrt(q)*psi -> sine coefficients -> generalized eigenbasis
-> exponential -> chi nodes -> psi nodes`.
The full resulting map on psi is precomputed, including both sqrt(q)
conversions, and stored input-major for the GPU. Both particle components
and both energy-DG coefficients use this map. It does not reset the beam,
replace the incident profile, or clip the angular state.

The 96x96 Gauss rule resolves matrix entries; 64x64 versus 96x96 relative
differences are below 7e-15. An independent integration of the expanded
strong divergence agrees with K to 1.14e-14 relative error. The mixed
contribution has 10.48% of K's Frobenius norm and is explicitly checked.
The generalized eigensystem, zero-step identity, manufactured eigenmode
and independent dense matrix exponential checks pass. The GPU action on
500 energy groups and two distinct angular planes agrees with host action
to maximum absolute error 4.45e-16. Details are in the operator JSON.

## Full run

- Bone230, 0–40 cm, 2000 steps (dx=0.02 cm).
- 500 energy groups, 1–260 MeV; 11x11 angular nodes/modes.
- 14x14 lateral cells, original transverse domain and input profiles.
- Original transport, energy straggling, loss and weak secondary source.
- FLUKA unrestricted PBONE stopping for **both primary and secondary**;
  all 501 applied energy-face values are checked against its CSV.
- Source, binary, operator, baseline and physics input hashes are recorded
  in `angle11/fluka_S/run_manifest.json`. Source is archived in
  `solver_source.tar.gz`; operator files are on persistent disk.

The short run is under `angle11/smoke/`; full outputs are under
`angle11/fluka_S/`. `pipeline.log` records the solve and analysis.
`bone230_full_metric_sine_idd.pdf`, `normalized_curves.csv`,
`comparison_metrics.csv` and `summary.json` contain the comparison.

Primary IDD uses `primary_continuous`; total IDD uses `primary_material +
secondary_material`. Displayed curves alone are clipped at zero and
independently peak normalized, without depth shifts. Comparison includes
FLUKA, original full-metric Q1 with original S, and the earlier small-angle
FD/DST trial with FLUKA S. Neither comparison isolates every change: the
Q1 run has a different S; the FD/DST run has a different angular model.
The separate legacy `idd_angle_102a*`/`idd_102_plus_102a*` diagnostics still
use the Q1 angular-energy audit and are **not** Galerkin-consistent angular
energy diagnostics; this analysis does not use them.

The previous 41x41 small-angle calculation remains paused. This pipeline
does not resume it or modify the Figure 9 comparison PDF.

## Reproduction

From the repository root, with fresh output directories:

```bash
python3 verification/figure9/prepare_full_metric_sine_source.py --output /tmp/new-bfpn-full-metric-sine-source
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/prepare_full_metric_sine_angle.py
cmake -S verification/figure9 -B verification/figure9/build-full-metric-sine -DSOURCE=/tmp/new-bfpn-full-metric-sine-source -DCMAKE_BUILD_TYPE=Release
cmake --build verification/figure9/build-full-metric-sine --target bfp_full_metric_solver test_full_metric_sine_gpu -j 4
BFPN_FULL_METRIC_SINE_ANGLE_FILE="$PWD/verification/figure9/eq112_113_weak_reference_secondary/full_metric_sine_bone230/operators/bone230_n11_full_metric.bin" verification/figure9/build-full-metric-sine/test_full_metric_sine_gpu verification/figure9/eq112_113_weak_reference_secondary/full_metric_sine_bone230/operators/bone230_n11_full_metric.bin
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_full_metric_sine.py 230 --smoke
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_full_metric_sine.py 230
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_full_metric_sine.py
```

## Completed result

The 2000-step run completed in 701.0 seconds. All dose-audit fields are
finite; final depth is 40 cm. The maximum applied stopping-face error is
7.11e-15 MeV/cm, and primary/secondary stopping values are identical.

| Component | R80 minus FLUKA (mm) | 0–25 cm MAE / RMSE (pp) | Maximum difference (pp) |
|---|---:|---:|---:|
| Primary continuous | -0.143 | 1.977 / 2.166 | 3.082 |
| Total | -0.344 | 2.357 / 2.668 | 5.782 |

At 21.52 cm the raw primary/total minima are -0.010735/-0.010710,
respectively, or -0.0615%/-0.0534% of their positive peaks. This is a small
but finite negative tail, not just roundoff. No angular positivity
preservation is claimed; the full coupled calculation also retains its
original energy CN and spatial scheme. The current experiment does not
isolate the source of those negatives. `negativity_audit.json` records
minimum locations and counts. Negative states were not clipped during
transport; only displayed/compared normalized curves are clipped.

This 11x11 experiment preserves the full angular model, but its FLUKA
errors are higher than those of the previous small-angle FD/DST trial.
This does not establish which method has lower discretization error for
the full original equation. A common-S full-metric Q1 comparison and sine
basis refinement would be needed to assess that question.
