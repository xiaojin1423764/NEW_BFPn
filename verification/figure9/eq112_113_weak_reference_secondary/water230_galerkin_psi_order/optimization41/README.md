# Water230, 41x41 Galerkin continuation

The original full-metric weighted sine Galerkin operator, 0.02 cm step,
500 energy groups, 14x14 lateral grid, FLUKA stopping inputs, and unweighted
psi1/psi2 integral definitions are preserved. No modal truncation, clipping,
small-angle replacement, or precision reduction is introduced.

Optimization: apply the exact same semidiscrete exponential as
L * diag(exp(-tau_g lambda)) * R with FP64 batched cuBLAS DGEMM. Only the
shared L/R and per-energy decay vectors are stored. Reflection symmetry
further splits the exact operator into all four parity sectors (dimensions
441, 420, 420, 400 at 41x41), reducing transform arithmetic about fourfold.
The full spectral prototype used 51,936,184 bytes instead of the approximately
11.3 GB dense propagators; the final parity representation is smaller still.
The strict full source only uses its sparse angular representation, so its
unused dense duplicate is removed. Spatial predictor/flux workspaces are
bounded to eight energy groups, exploiting independence of energy planes.
The angular energy diagnostic now handles multiple nodes per CUDA thread.
The executable is compiled with Release optimization for sm_120.

`optimization.patch` is relative to ../source. The final source is preserved
in ../optimized_source. `bfp_full_metric_solver` is a saved executable.
`../../../run_water230_galerkin_41.py` implements validation and launch
(use the Figure9 venv from the repository root). Each run has input, binary,
operator and source hashes in run_manifest.json.

`validation.json` compares 100 steps of original/optimized 11 and 21 grids
and yesterday's corresponding prefixes, including every energy-group moment
and every dose-audit column. The `parity11_100` and `parity21_100` directories validate the final
implementation. Earlier `optimized*` experiments and `spectral_v1*` files
are retained as measurements of the first prototype, which was rejected
because its 21-grid angle solve was slower.
Operator JSON files also record quadrature refinement, strong/weak form,
generalized eigen residual, zero-step identity and independent dense expm
checks (41 uses 96 versus 128 quadrature points per axis).
These are equivalence checks; they do not assert angular-grid convergence.

`status.json` records the current queue phase. Formal 41-grid output goes to
../angle41/fluka_S, with 2000 steps over 40 cm and 1,000,000 rows in
energy_moments.txt on completion. Moments are integrated histories with the
same five columns as yesterday, not full phase-space checkpoints. Solver
writes the histories at completion, so run.log is the live progress source.
The `angle41_parity_smoke10` 10-step smoke must complete and validate before
production starts. Its moments and dose are also compared against the full
spectral 41-grid prototype (`angle41_smoke10`).
A failed validation stops the queue automatically.

The unmodified secondary-source sampling at 41x41 reports 4377 nonfinite
Gamma PDF point samples (zero-angle singularities for shape below one),
which its existing code sets to zero before row normalization. No fallback
rows occur and probability closure is about 1.7e-15. The optimization
preserves this original source handling; equivalence checks do not validate
this source-model discretization or continuum convergence.

Measured final validation: 21-grid 100-step wall time 141.76 -> 118.49 s,
with stepping time 121.95 -> 116.71 s. The 41-grid spectral prototype
10-step stepping time 111.97 -> 60.48 s (angle 70.87 -> 19.12 s).
The 41-grid estimate is about 3.4 hours for 2000 steps, subject to
load and nonlinear work later in the trajectory. Both yesterday's full
moment-file hashes were rechecked unchanged after validation.
