# Bone230: centered-difference angular diffusion comparison

The follow-up [FLUKA stopping replacement](fluka_stopping/README.md) runs
both angular grids over the complete 40 cm domain. It finds that the measured
PBONE S(E) removes most of the distal range offset in the full solver while
slightly increasing peak-normalized entrance plateau errors.

The isolated angle step uses the five-point centered Laplacian, zero-boundary
DST-I modes, and a Crank–Nicolson multiplier, matching the angular operator
in `BFPn_GPU/src/angle_diffusion.cu`. The rest of the `new-bfpn` solver and
the bone230 baseline inputs are unchanged. Runs use 2000 depth steps, 500
energy groups, 14×14 lateral cells, and 11×11 or 21×21 angular nodes.

The scores below compare independently peak-normalized curves with FLUKA on
the 299-node entrance plateau. Units are percentage points. Primary uses
`primary_continuous`; total uses `primary_material + secondary_material`.
This matches the earlier Figure 9 scoring convention.

| Angle step | Grid | Primary MAE | Primary RMSE | Total MAE | Total RMSE |
|---|---:|---:|---:|---:|---:|
| Full-metric Q1 + PCG | 11×11 | 1.094 | 1.108 | 1.447 | 1.514 |
| Centered Laplacian + DST-I | 11×11 | 0.582 | 0.606 | 0.854 | 0.966 |
| Full-metric Q1 + PCG | 21×21 | 1.673 | 1.682 | 2.039 | 2.080 |
| Centered Laplacian + DST-I | 21×21 | 0.959 | 0.972 | 1.211 | 1.287 |

Both centered-difference runs completed all 2000 depths with finite dose
audit values. Their MAE and RMSE are lower than the Q1/PCG values at the
same grids, but increase from 11×11 to 21×21. This is a change of angular
operator as well as a change of linear-solver method: the centered Laplacian
omits the variable projected-angle metric in the Q1 operator. Lower error
against FLUKA here does not establish angular convergence or identify which
operator better approximates the intended equation.

The precomputed DST-I CN matrix was compared with a direct solution of the
five-point CN system. Maximum entry differences were 1.2e-15 (11×11) and
2.8e-15 (21×21). The angle moment diagnostic still uses the original Q1
operator; the reported Eq. (112)/(113) dose components and scores do not use
that diagnostic.

Reproduction: `prepare_centered_fd_source.py` applies
`centered_fd_angle.patch` to `uv-source` in a fresh directory;
`prepare_centered_fd_angle.py` generates the operator files;
`run_centered_fd_bone230.py` runs the smoke or full comparison. Per-run
commands, hashes, metrics, logs, and dose audit files are in `angle11/full`
and `angle21/full`.
