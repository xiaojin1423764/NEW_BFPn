# Full projected Boltzmann CUDA solver

This directory contains the CUDA replacement for the small-angle DST module in
`/home/xj/BFPn_GPU_Solver/src/angle_diffusion.cu`.

The rest of the paper implementation remains the reference for:

- `bfpm_solver.cu`: Strang sequence, streaming, primary/secondary states, IDD;
- `energy_solver.cu`: energy DG/CN and endpoint-centered source;
- `spatial_transport.cu`: transverse MUSCL transport;
- `collision_integral.cu`: catastrophic-scattering kernels.

`angle_diffusion.cu/.cuh` intentionally preserve the original
`AngleDiffusionSolver` constructor and `solveEq19` interface. They can replace
the files with the same names in that source tree. The replacement changes only
the angle step:

1. assemble the full projected `G11/G12/G22` tensor with bilinear Q1 elements;
2. use 2x2 Gauss--Legendre quadrature and homogeneous Dirichlet elimination;
3. form the symmetric nine-point `D_G = -M_L^-1 K_G` stencil;
4. solve `(W-kappa*D_G) chi_new = (W+kappa*D_G) chi_old` by one-block-per-plane
   Jacobi-PCG, with `chi=sqrt(q)*U` and `W=q^-2`.

State layout is unchanged: `[energy][yz cell][v][u]`. Both energy DG modes call
the same angle solver, as in the existing `bfpm_solver.cu` workflow.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/test_full_metric_angle --host-only
```

The host-only test checks exact stencil symmetry and second-order convergence
against a manufactured solution of the full variable-metric operator. Running
without `--host-only` additionally launches a batched PCG-CN smoke test when a
CUDA device is accessible.

The December 2026 cuboid audit used CUDA 12.8 and an RTX 5080 for host and GPU
checks. See [the term-by-term audit](../../../../verification/figure9/CUBOID_EQUATION_AUDIT.md)
for the tested build, source projection, dose convention, and remaining limits.

## Build the complete equation solver

The optional integrated target makes a private build-tree copy of the paper
implementation, applies `patch_integrated_sources.cmake`, overlays the
full-metric angle files, and compiles the energy/transport/collision/IDD
executable. The original repository remains unchanged. The overlay adds the
projection factors that are absent from the paper's small-angle equation:

- `sqrt(q)` in the energy DG/SIPG operator and catastrophic loss;
- one angle-dependent block-Thomas factorization per angular node;
- `q(input)^-1` in the catastrophic source;
- `q^-3/2` in physical angular quadrature and IDD diagnostics;
- `q^-3/2` in the initial discrete beam normalization.

```bash
cmake -S . -B build-integrated \
  -DBUILD_INTEGRATED_BFP_SOLVER=ON \
  -DPAPER_SOLVER_ROOT=/home/xj/BFPn_GPU_Solver
cmake --build build-integrated -j --target bfp_full_metric_solver
```

The resulting executable is
`build-integrated/bin/bfp_full_metric_solver` and accepts the same command-line
options as the paper solver. Use the full-memory strict energy path; the overlay
actively rejects non-Eq15, `--streaming-full`, lite-memory, and legacy-energy modes because
their paper-specific caches and diagnostics are not yet fully projected. Its
Strang sequence then uses the report's P1-DG/SIPG/CN energy step, MUSCL transport,
full Q1 metric angle step, endpoint-centered first-scatter source, and projected
IDD quadrature.

The explicit MUSCL–Heun transverse step automatically subcycles to
`h * max(|u|/dy + |v|/dz) <= 0.45`. This preserves the outer Strang step.
Velocity geometry is cached and must remain immutable for a solver instance.
The experimental transverse CN option is unchanged.

Use `--projected-source-weak-form` for the incoming-energy weak projection.
It retains both input DG modes, permits self-bin transfer, and includes all
available input angular rows, including the highest group. The output source
still uses the documented Remark 1 approximation `Q2=0`. This does not discard
the input slope. The material IDD of Eq.10.8/10.9 retains catastrophic loss in
both populations; source-energy adjustments are separate diagnostic options.

`--no-spatial-clipping` disables spatial positivity clipping for both primary
and secondary mean coefficients. The integrated overlay fixes the original
coupled path, which applied this option only to primary. DG slope transport
continues to preserve signs. This option restores the requested behavior; it
does not enforce positivity or establish physical dose agreement. The water230
stage energy audit and controlled runs are recorded under
`verification/figure9/water230_depth_energy_order_angle11/discrete_energy_ledger/`.

Physical primary-plus-secondary IDD still requires the same tabulated
catastrophic kernel inputs used by the paper implementation. Without those
tables, use `--primary-only`; a synthetic source is only a numerical test.

## Eq. (102a) angular-boundary diagnostic

The full-memory executable evaluates the angular-diffusion energy moment with
the same Q1 stiffness stencil used by the CN angle step. It writes:

- `idd_output.txt`: Eq. (102), the material-deposition IDD;
- `idd_angle_102a_output.txt`: Eq. (102a), the finite-angle boundary moment;
- `idd_102_plus_102a_output.txt`: the literal sum of the preceding curves.

The Eq. (102a) kernel applies the angular operator to both energy-DG modes of
`sqrt(q)*psi_tilde`, uses the exact P1 energy moment, and then integrates over
the transverse and angular grids. With the current homogeneous-Dirichlet
angular boundary, this is a truncation-leakage diagnostic rather than material
dose. It must approach zero as the angular domain becomes large enough.
