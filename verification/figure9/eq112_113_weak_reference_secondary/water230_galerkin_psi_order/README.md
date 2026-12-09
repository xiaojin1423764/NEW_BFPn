# Water 230 MeV: full-metric sine Galerkin with psi1/psi2 histories

Only Galerkin runs at 11x11 and 21x21; full 2000 depth steps over 40 cm, 500 energy groups, lateral 14x14, original full q/G angular operator. Both particle components use the material FLUKA unrestricted S(E). Existing no-history results remain untouched. Run `verification/figure9/run_water230_galerkin_moments.py` from repository root using the Figure9 venv.

`angle11/fluka_S/energy_moments.txt` and `angle21/fluka_S/energy_moments.txt` have 1,000,000 rows each on completion, columns `step x_cm g psi1_integral psi2_integral`, 17 significant digits. Each psi component is the sum of primary and secondary DG coefficients, integrated over dy dz du dv without angular Jacobian, with trapezoidal yz and uniform interior angular weights. No clipping or peak normalization. This matches the prior Eq.25 moment diagnostic; these are integrated histories, not full phase-space checkpoints. Data cover every completed depth step and every energy group. A third angular grid/reference will still be needed to estimate convergence order reliably.

The diagnostic-only source patch `verification/figure9/full_metric_sine_moments.patch` changes the reduction/writer only. The angular and transport algorithms are unchanged. Both 10-step smokes compare their IDD output with previous Galerkin smokes before full runs start. Exact patched source and executable are preserved here; commands, input hashes, operator metadata, row checks and file hashes are recorded per run. `batch_status.json` and `batch.log` report progress. All four operator files already exist in full_metric_four_cases[_angle21]/operators; manifests record their absolute paths and hashes.

Background queue starts no PCG, bone or water100 jobs. It exits after the two water230 runs. psi history is written at run completion, so a running process is not a disk checkpoint.

## 41x41 continuation and further operator optimization

The 41x41 production run uses the compact parity Galerkin operator and the
validated energy/transverse/source implementation described in
[energy_spatial_optimization/README.md](energy_spatial_optimization/README.md).
Live queue status: energy_spatial_optimization/status.json; live solver log:
angle41/fluka_S/run.log. Formal output keeps yesterday's moment convention.
The earlier incomplete 41-grid run was preserved in
angle41/fluka_S_before_energy_spatial; its process was replaced after operator
tests. The current queue validates full 11/21-grid prefixes and a 41-grid smoke
before production, then validates and hashes the final 1,000,000 moment rows.

## Eq.(25) angular refinement result

The full 41-grid run and output checks are complete. Analysis is in
[eq25_angular_convergence/README.md](eq25_angular_convergence/README.md).
Using all 2000 depths and 500 energy groups, full-depth Cauchy differences
are psi1: 0.4974593580 (11/21), 0.5210954634 (21/41); psi2:
0.04799992892 (11/21), 0.02257744223 (21/41). Fitting the actual unequal
angular spacings gives effective p=0.02913 and 1.31313. Psi1 differences
do not decrease, so these results do not establish second-order angular
convergence. The paper's original Eq.(25) tests depth/energy refinement;
this analysis applies its norm to angular refinement only.
