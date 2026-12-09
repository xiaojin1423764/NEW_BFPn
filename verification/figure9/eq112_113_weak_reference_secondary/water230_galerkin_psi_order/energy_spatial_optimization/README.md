# Energy / transverse transport optimization, water230

This revision builds on the validated FP64 parity Galerkin angle solver.
The energy DG/CN discretization, MUSCL limiter, boundary conditions, stopping
and secondary-source inputs, clipping rules and moment definitions are unchanged.

Changes:

- Store cached energy factors as [matrix component, energy, angle], allowing
  adjacent CUDA lanes to load adjacent factors. Carry the preceding forward
  elimination result and old-state neighbours in registers.
- Map transverse CUDA threads to contiguous angle entries. Fuse flux and
  predictor evaluation, then fuse predicted flux and correction. Two bounded
  eight-energy workspaces replace three workspaces per transport solver.
- Factor the weak secondary source into an angular convolution for each
  input energy, followed by its sparse energy contraction. The old tiled kernel
  repeated angular convolutions across output energy tiles. The two intermediate
  fields reuse the existing strict-update scratch arrays before their next use;
  no new full phase-space arrays are allocated. Both stages run on the same
  CUDA stream before the strict energy update overwrites this scratch space.

The last change is an algebraic separation of the SAME source operator.
The positivity rule and input DG slope contribution are retained. Input energy
indices remain in their original ascending summation order.

Validation:

`kernel_benchmark_with_source.log` tests the exact reference and candidate
kernels at 11/21/41 angular grids with 500 energy groups. Energy tests include
both species, nonzero source slopes, two step sizes and both SIPG boundary
options. Transverse tests cover all seven limiters, signed/positive states,
zero/replicated inflow, and the full 15x15 nodal lateral grid. Synthetic source
tests cover signed primary DG coefficients, nonzero input slopes and both
legacy dg-weight settings. Test code and a saved test binary are retained here.

Kernel times use CUDA events with the old production process temporarily
stopped. Each test resumes that process in a finally block. These timings
are kernel benchmarks on eight lateral positions, not whole-run speedups. The
transverse tests use eight complete energy planes at the production lateral
and angular dimensions.

`validation.json` compares all moment rows and dose-audit columns from
11/21-grid 100-step complete runs against the preceding solver, the original
solver, and yesterday's saved prefixes. It also compares a complete 41-grid
10-step run against both the parity and full spectral versions. Independent
angle-operator verification remains in ../optimization41/operators.
Checks establish numerical equivalence; they do not establish continuum
convergence. The inherited 41-grid Gamma PDF zero-angle handling is unchanged;
see ../optimization41/README.md for the known source-discretization limitation.

The attempted small side-by-side integration run could not fit the conservative
memory reserve alongside the 41-grid production job. It was abandoned without
changing that job's state. After kernel equivalence passed, the incomplete
production run was stopped and preserved as ../angle41/fluka_S_before_energy_spatial.
`replacement.json` records the replacement. Full integration checks must all
pass before starting the replacement 2000-step production run. The prior run
had no recoverable phase-space checkpoint, so the replacement starts at x=0.

Progress: status.json; queue: batch.log; formal output: ../angle41/fluka_S.
The final energy_moments.txt has 1,000,000 rows and the same five columns as
before. Histories are written at completion. The queue automatically validates
them and records output hashes. `run_water230_energy_spatial_optimized.py`
in verification/figure9 implements this queue.

Final integration measurements (FP64, 41x41, 14x14 lateral, 500 groups):

| Phase | Previous seconds / step | This revision seconds / step | Speedup |
| --- | ---: | ---: | ---: |
| Energy including secondary source | 2.67705 | 1.35237 | 1.98x |
| Transverse transport | 0.54920 | 0.50175 | 1.09x |
| Whole step | 6.04836 | 4.66183 | 1.30x |

These are 10-step complete-run measurements, not synthetic kernel estimates.
The integrated 11/21 transverse phase was slightly slower (3.67 -> 3.97 s
and 12.61 -> 13.73 s per 100 steps); the 41-grid phase improved. Whole-step
times improved on all three grids. Performance.json retains all phases.
The new-versus-previous psi histories differ by less than 1e-14 relative to
each component's column maximum across all three validation runs.
The estimated replacement production duration is 2.6 hours from restart.
