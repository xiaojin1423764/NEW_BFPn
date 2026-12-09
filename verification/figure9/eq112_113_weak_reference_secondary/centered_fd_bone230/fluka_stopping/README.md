# Bone230 full transport with FLUKA stopping

The completed `angle11/full` run is the fixed bone230 comparison baseline;
see the [bone baseline lock](../../../BONE_BASELINE.md). The 21x21 result
is retained as an angular-grid comparison.

## Results

Both 11x11 and 21x21 completed all 2000 steps (40 cm), with finite dose
audits. Errors are percentage points. The 0–25 cm range includes the peak
and distal edge with fewer post-range zero values than the full 40 cm domain.

| Grid | Component | Stopping | R80 - FLUKA / mm | Plateau MAE / RMSE | 0–25 cm MAE / RMSE |
|---|---|---|---:|---:|---:|
| 11x11 | Primary | Original | +2.438 | 0.582 / 0.606 | 2.046 / 6.158 |
| 11x11 | Primary | FLUKA S(E) | +0.109 | 0.791 / 0.811 | 0.623 / 0.728 |
| 11x11 | Total | Original | +2.252 | 0.854 / 0.966 | 1.860 / 5.532 |
| 11x11 | Total | FLUKA S(E) | -0.073 | 1.098 / 1.187 | 0.821 / 0.975 |
| 21x21 | Primary | Original | +2.362 | 0.959 / 0.972 | 2.380 / 6.099 |
| 21x21 | Primary | FLUKA S(E) | +0.033 | 1.158 / 1.171 | 0.961 / 1.082 |
| 21x21 | Total | Original | +2.178 | 1.211 / 1.287 | 2.169 / 5.440 |
| 21x21 | Total | FLUKA S(E) | -0.145 | 1.443 / 1.506 | 1.089 / 1.234 |

[Three-page IDD comparison](idd_fluka_stopping_comparison.pdf) includes one
page per grid and a direct comparison of the two substituted grids. The
exact metrics, including 0–40 cm scores, are in `comparison_metrics.csv`;
normalized IDD samples are in `idd_angle11_normalized.csv` and
`idd_angle21_normalized.csv`.

The stopping substitution shortens full-transport primary R80 by 2.329 mm
at both angular grids, nearly the 2.342 mm found in the separate FV energy
diagnostic. Total R80 shifts by about 2.324 mm. The remaining primary R80
offset is +0.109 mm at 11x11 and +0.033 mm at 21x21; total is -0.073 and
-0.145 mm. The full IDD MAE/RMSE improve markedly, while normalized entrance
plateau MAE/RMSE increase. After substitution, 21x21 has higher plateau and
full-domain error than 11x11, so proximity to FLUKA does not establish angular
convergence. The residual plateau difference and total-model validity
require separate investigation.

An [independent ψ₁/ψ₂ angular refinement probe](../../../psi_angle_convergence/bone230_fluka_S/README.md)
compares 5×5, 11×11 and 21×21 integrated state coefficients over the first
10 cm without using dose MAE or RMSE.

This controlled diagnostic substitutes the measured FLUKA 4-5.2 PBONE
unrestricted proton stopping power for S(E), for both primary and secondary
protons. T(E), loss and source cross sections, source kernel, incoming beam,
spatial grid, depth steps, angular operator and dose formulas match the
archived centered-FD runs in the parent directory.

## Implementation and controls

- The solver is built from an isolated copy of figure9/uv-source, applying
  centered_fd_angle.patch and fluka_stopping_table.patch in that order.
- The new --stopping-table option reads energy_MeV,stopping_MeV_per_cm.
  All energy faces must be covered. Nonfinite, duplicate and nonpositive
  table values are rejected; extrapolation is prohibited.
- The absolute table is divided by energy_density once to give the solver's
  internal mass stopping units. Both primary and secondary S arrays are
  replaced. stopping_faces_audit.csv records the values converted back to
  MeV/cm for independent comparison with the input CSV.
- The existing --paper-strict numerical settings are retained. The log
  explicitly records the diagnostic departure from the paper's S formula.
- The 11x11 short run without a table matches the original binary exactly
  in every dose audit column (10 steps). The FLUKA-table short run matches
  the input stopping values to floating point precision.
- Angular matrices are regenerated with the system Python/NumPy version;
  their SHA-256 values match both archived baseline run manifests exactly.

The raw FLUKA table and its extraction are documented in
[the stopping audit](../../../fluka_unrestricted_stopping/README.md).
Per-run manifests record command lines, binaries, source files, physical
input hashes and the stopping table hash. A run is complete only when its
status.json has complete=true and all 2000 dose rows are finite.

## Reproduce from the repository root

```bash
python3 verification/figure9/prepare_fluka_stopping_source.py --output /tmp/new-bfpn-fluka-stopping-source
cmake -S verification/figure9 -B verification/figure9/build-fluka-stopping -DSOURCE=/tmp/new-bfpn-fluka-stopping-source -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build verification/figure9/build-fluka-stopping --target bfp_full_metric_solver -j2
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/prepare_centered_fd_angle.py --angle 11
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/prepare_centered_fd_angle.py --angle 21
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_fluka_stopping_bone230.py 11
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_fluka_stopping_bone230.py 21 --mode smoke
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_fluka_stopping_bone230.py 21
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_full_fluka_stopping.py
```

Use an unused source/output directory for a new execution. The runner refuses
to overwrite an existing status file.

## Comparison convention

Primary is primary_continuous, omitting catastrophic-loss scoring. Total is
primary_material + secondary_material. Negative plotted dose is clipped to
zero and each curve is normalized to its own peak, without depth shifts.
The FLUKA reference is interpolated at solver depths. MAE and RMSE are in
percentage points and use equal node weights.

Plateau is 0 < depth < 6 cm (299 nodes). Full-domain scores are reported
separately for 0 < depth <=25 cm and <=40 cm; more post-range zero values
reduce full-domain averages. R80 is linearly interpolated on the distal edge.
