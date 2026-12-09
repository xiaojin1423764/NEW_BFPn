# Water230 optimized PCG 11/21/41 and Eq.(25) angular convergence

Only water230 is run. Full 2000 depth steps over 40 cm, dt=0.02 cm,
500 energy groups on [1,260] MeV, lateral 14x14, angular interior grids
11x11, 21x21 and 41x41. All q/G metric factors and both mixed terms remain.
This is the original Q1 angular discretization and Crank-Nicolson update,
solved with Jacobi-preconditioned CG, tolerance 1e-10 and at most 200 iterations.
No change to stopping/secondary inputs, modal state, quadrature or clipping.
It is distinct from the sine Galerkin exponential used in the previous run.

PCG optimization:

- Multi-node CUDA threads remove the 1024-node block restriction. At 41x41,
  512 threads each process at most four nodes.
- Transpose the nine stencil coefficients to [stencil slot, angle] so
  neighbouring CUDA lanes read neighbouring coefficients.
- Keep RHS, recurrence residual and inverse Jacobi diagonal in registers;
  reduce shared state from five to two angular vectors.
- Fuse residual-norm and preconditioned-dot-product reductions to share
  barriers. Cache the inverse diagonal. Keep an independent b-Ax check.
- Compile Release sm_120 for the actual GPU.

Energy factors/recurrence, transverse MUSCL and exact algebraic source
separation use the previously validated optimization from
../water230_galerkin_psi_order/energy_spatial_optimization/source.
The integrated angular dose diagnostic is generalized to multiple nodes
per CUDA thread without changing its formula.

Validation:

`bench_pcg.cu` calls the exact old and optimized PCG kernels at 11/21 grids.
At all three grids it tests 500 physical water energy groups, signed states,
zero states and tails of size 1e-12 and 1e-100. Every solve recomputes its
true residual independently of the stopping recurrence. Results are in
kernel_validation/benchmark.log. The original 41-node implementation does
not exist, so 41-grid equivalence uses an independent CPU sparse-direct
check of the SAME Q1/CN system, in verify_water230_pcg_kernel.py. It checks
nine representative energies at all three grids. Validation and test state
artifacts are retained in kernel_validation/.

Kernel benchmark: 21-grid 0.865 -> 0.628 ms for 4000 angular planes, about
1.38x; this is a synthetic state benchmark, not a whole-solver speedup.
GPU/CPU true relative residuals are below 1e-10 in these checks. The
optimized 11/21 results differ from the old kernel by less than 6e-16
absolute in the kernel test. Final integration checks also require all
significant RHS true residuals <1e-9, zero significant breakdown/max-iteration
failures, and no significant residual over 1e-9.

Queue order:

1. Compare original/optimized complete 100-step 11/21 runs, including
   every psi1/psi2 energy-group moment and dose-audit column. PCG21 is also
   compared to its existing full-run prefix.
2. Run and validate a complete 41-grid 10-step smoke.
3. Fill the missing PCG11 full psi history. The old full PCG11 had no
   energy_moments.txt; existing outputs are preserved.
4. Run the full optimized PCG41 and validate all 1,000,000 moment rows,
   energy/depth alignment, stopping faces, dose audits and PCG residuals.
5. Automatically calculate the Eq.(25) norm and actual-spacing effective
   order, and save CSV/JSON/PDF/PNG results in eq25_angular_convergence/.

PCG21 reuses the completed prior run via angle21/fluka_S symlink. Its input
and moment hashes are checked. No Galerkin histories enter PCG differences.
The moment convention is primary+secondary, integrated over dy dz du dv,
trapezoidal yz, uniform angular interior weights, no angular Jacobian,
clipping or normalization. Error is sum(abs(PsiN-PsiM))*0.02*(259/500), with
absolute values AFTER integration as in Eq.(25). Effective p solves
E11,21/E21,41=(h11^p-h21^p)/(h21^p-h41^p), h=2/(n+1). It is an angular
refinement adaptation of the paper's depth/energy error norm; no assumed
second-order convergence and no full phase-space norm claim.

Inherited limitation: the old secondary Gamma PDF point-sampling handling
of zero-angle singularities is preserved (41-grid audit previously had
4377 zeroed samples with no fallback rows). This validation establishes
implementation equivalence, not correctness of that model or asymptotic
angular convergence. Other fixed grid errors can mask the angular error.

Monitor status.json, batch.log and per-run run.log. Moments are written
at completion; there is no restartable phase-space checkpoint. Source and
binary hashes, commands and inputs are in run_manifest.json per output.
The patched source and executable are saved here. Reproduction patch
pcg_optimization.patch is relative to the original PCG moments source in
../pcg_galerkin_bone_water230_moments/reproducibility/pcg/source.
Runner: verification/figure9/run_water230_pcg_41.py.

Integration validation passed: 11-grid 100-step wall time 31.63 -> 22.01 s;
21-grid 113.81 -> 77.65 s (1.47x). New/old integrated psi differences are
below 1e-14 relative to each component column maximum. The 41-grid smoke
10-step stepping time was 36.84 s (3.684 s/step), with maximum significant
true PCG residual 2.98e-11 and no breakdown or max-iteration failure.
Estimated full PCG41 duration is about 2 hours, plus the preceding PCG11
history fill. These are estimates from a short early-depth test.
