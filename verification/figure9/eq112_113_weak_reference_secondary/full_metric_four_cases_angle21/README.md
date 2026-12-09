# Full angular operator: 11x11 versus 21x21

Four cases: water100, water230, bone100, bone230. Both Q1 + lumped weighted mass + CN + Jacobi PCG and weighted sine Galerkin + exact semidiscrete exponential retain the original q and full G (including mixed terms). Both primary and secondary stopping use the same material-specific unrestricted FLUKA S(E). Full runs use 2000 depth steps, 500 energy groups, 14x14 lateral nodes, and 21x21 angular interior nodes. The 11x11 reference uses identical non-angular parameters.

The previously paused small-angle 41x41 process (PID 10314) was terminated on explicit user instruction `结束41`. No checkpoint existed; saved files were retained. Its 9456 MiB GPU allocation had prevented the first 21x21 memory preflight. That failed smoke is retained in `water100/pcg/smoke_failed_memory_preflight`.

All four 21x21 sine operators pass weak/strong assembly, 64/96-point quadrature, generalized eigenpair, direct exponential, manufactured eigenmode, and zero-step checks; see each operator JSON. The shared GPU loader/action on bone230 (500 energies x 2 planes, 441 angles) agrees with independent host matrix application to maximum absolute error 4.44089e-16.

Run from the repository root with OPENBLAS_NUM_THREADS=1 using verification/figure9/venv/bin/python:

1. `verification/figure9/prepare_full_metric_sine_angle.py --case CASE --angle 21 --output-base verification/figure9/eq112_113_weak_reference_secondary/full_metric_four_cases_angle21` for each case (already done).
2. `verification/figure9/run_full_metric_angle21_batch.py`: eight short checks, eight full runs, then both analysis scripts. Completed stages are skipped; failed directories must be preserved/renamed before retry.
3. Inspect `batch_status.json` and `batch.log` for current progress. Each run has its own command/source/input provenance, status and log.

Results: `pcg_vs_galerkin_four_cases.pdf`, `comparison_metrics.csv`, `angle11_vs21_refinement.pdf`, `refinement_metrics.csv`, `REFINEMENT.md`. Each peak-normalized curve is compared without depth shifts; raw negatives are retained and separately reported. RMSE intervals include Bragg peaks: 0-10 cm for 100 MeV, 0-40 cm for water230, 0-25 cm for bone230. Better FLUKA agreement is not a proof of PDE convergence. Two angular grids do not determine convergence order. PCG uses CN and Galerkin uses an exponential, so method comparisons also include different angular time integration.
