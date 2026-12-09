# Bone230: full-metric Q1/PCG + FLUKA S versus sine Galerkin

The PCG run keeps the original angular q and G coefficients, both mixed
terms, Q1 symmetric nine-point weak discretization, lumped q^-2 weighted
mass, CN time step, and Jacobi-preconditioned CG. There is no small-angle
approximation. Grid: 2000 depth steps to 40 cm, 500 energy groups,
11x11 angular nodes, 14x14 lateral cells. FLUKA unrestricted PBONE stopping
is applied to both primary and secondary, with identical tables, initial
profiles, energy/transport/source implementation and scoring to the
full-metric sine Galerkin run.

The PCG tolerance is 1e-10 with at most 200 iterations. The old absolute
1e-30 denominator floor is set to zero so that it cannot cause premature
breakdown. Existing true-residual instrumentation recomputes b-Ax and
reports statistics separately for the two energy-DG fields at shutdown.
The audit's significant systems have ||b|| > 1e-7. A completed run must
have no significant breakdown/max-iteration failures and maximum true
relative residual below 1e-9. Lower-norm tail systems are not covered by
that relative-residual claim; their counters are retained in the log.

The short run is in `angle11/smoke`, full run in `angle11/fluka_S`.
`pipeline.log` records solve completion and comparison. Source archive,
source hashes, binary hash, input hashes, table hash and command are
saved. All 501 applied stopping-face values must match FLUKA interpolation,
and primary/secondary stopping must agree exactly. Dose output must have
2000 finite rows and finish at 40 cm.

`bone230_pcg_vs_galerkin.pdf` compares the two complete runs against
FLUKA. `comparison_metrics.csv` records reference errors;
`normalized_curves.csv` records plotted curves; `summary.json` also records
pairwise differences. Both use primary_continuous and total
primary_material+secondary_material, with display-only clipping and
independent peak normalization. No depth shift is applied.

This comparison keeps the continuous angular model and S fixed, but both
angular spatial discretization and substep integration differ:
Q1/lumped mass/CN/PCG versus sine Galerkin/full weighted mass/exponential.
It cannot isolate Galerkin basis error from angular time-integration error,
or establish continuum accuracy from a single grid. More agreement with
FLUKA is recorded separately from mathematical convergence.

Reproduce from the repository root with fresh output directories:

```bash
python3 verification/figure9/prepare_pcg_fluka_source.py --output /tmp/new-bfpn-pcg-fluka-source
cmake -S verification/figure9 -B verification/figure9/build-pcg-fluka -DSOURCE=/tmp/new-bfpn-pcg-fluka-source -DCMAKE_BUILD_TYPE=Release
cmake --build verification/figure9/build-pcg-fluka --target bfp_full_metric_solver -j 4
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_pcg_fluka.py 230 --smoke
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_pcg_fluka.py 230
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_pcg_vs_galerkin.py
```

The 41x41 small-angle task remains paused and is not resumed by this run.

## Completed comparison

PCG completed 2000 steps in 690.9 seconds (Galerkin: 701.0 seconds on this
machine). All dose-audit fields are finite and final depth is 40 cm. The
maximum applied stopping-face error is 7.11e-15 MeV/cm. Both energy-DG
fields report maximum significant-system true residual 9.99999528e-11,
maximum 20 iterations, zero breakdowns and zero iteration-limit failures.

| Component | Method | R80 minus FLUKA (mm) | 0–25 cm MAE / RMSE (pp) | Maximum difference (pp) |
|---|---|---:|---:|---:|
| Primary | Q1/CN/PCG | +0.184 | 0.959 / 1.096 | 4.152 |
| Primary | Sine Galerkin/exponential | -0.143 | 1.977 / 2.166 | 3.082 |
| Total | Q1/CN/PCG | -0.0017 | 1.187 / 1.368 | 2.931 |
| Total | Sine Galerkin/exponential | -0.344 | 2.357 / 2.668 | 5.782 |

At this grid PCG has lower full-interval MAE/RMSE for both components and
closer total R80. Galerkin has a slightly closer primary R80 and smaller
maximum primary difference. This does not establish convergence order or
which discretization is closer to the exact full-PDE solution.

PCG has a small raw negative tail at 21.54 cm: primary/total minima are
-0.011785/-0.011771, or -0.0713%/-0.0626% of positive peaks. Galerkin also
has a negative tail. `negativity_audit.json` retains the PCG minimum depths
and counts; raw transport results were not clipped.
