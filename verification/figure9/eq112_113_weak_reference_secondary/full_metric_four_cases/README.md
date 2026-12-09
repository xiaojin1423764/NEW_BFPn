# Full-metric Galerkin versus PCG: four material/energy cases

Six new full coupled calculations cover water100, water230 and bone100,
with each case solved by weighted sine Galerkin and Q1/CN/PCG. Existing
bone230 full-metric runs are included by their original persistent paths.
No small-angle approximation is used in either method.

Grid: 2000 depth steps, 500 energy groups, 11x11 angular nodes/modes,
14x14 lateral cells, original domains and beam profiles. At 100 MeV the
length is 10 cm (dx=0.005); at 230 MeV it is 40 cm (dx=0.02). Density is
1 g/cm3 for water and 1.757 g/cm3 for bone. Primary and secondary both use
the same material's unrestricted FLUKA GETLET S table. Energy T, loss,
weak secondary source and transport paths remain common to the pair.

Galerkin retains chi=sqrt(q)*psi, full weighted mass q^-2 and full variable
G stiffness including both mixed terms. The generalized eigensystem is
advanced by exact finite-dimensional exponential. The corresponding
nodal state map includes both sqrt(q) conversions. Operators are validated
against the expanded continuous divergence, independent quadrature and
dense exponential. GPU matrix action is checked against the host action.
Each material/step operator is stored on persistent disk in `operators/`.
The shared kernel checks the configured dt and density against the run.

PCG uses the original symmetric Q1 nine-point weak form, lumped weighted
mass and CN, with Jacobi preconditioning, tolerance 1e-10, 200 iteration
limit and zero absolute breakdown floor. Its audit recomputes true residual
on significant systems (||b||>1e-7); each run checks no significant failures
and max true relative residual below 1e-9. It is not DST-preconditioned.

Each new combination has a short check in `<case>/<method>/smoke` and full
run in `<case>/<method>/fluka_S`. Manifests contain commands, source and
physics hashes, binary hashes, table hashes and operator metadata.
Stopping-face audits check all 501 applied values against the material
CSV and exact primary/secondary equality. Completed runs require 2000
finite dose rows and correct final depth. `pipeline.log` records the six
runs and final analysis in sequence; the 41x41 job remains paused.

Analysis verifies identical pair grids, physics inputs, command parameters
apart from executable/output, and every non-angular source file hash.
`pcg_vs_galerkin_four_cases.pdf` has one page per case; individual PDFs,
PNGs, normalized curve CSVs, `comparison_metrics.csv`,
`pairwise_differences.csv`, `summary.json` and `RESULTS.md` are generated.
Primary display uses primary_continuous at both energies; total uses
primary_material + secondary_material. Only displayed curves are clipped
at zero and independently peak normalized, without depth shifts. Raw dose
minima, their locations and negative-node counts are reported.

Comparison error intervals use 0-10 cm for water100/bone100, 0-40 cm
for water230 and 0-25 cm for bone230. All include the respective Bragg
peak; the shorter bone230 interval avoids excess post-range zeros. Whole-domain errors and
entrance-plateau errors are also retained. Winners are determined per
metric and component; “closer to FLUKA” at this grid does not prove lower
error to the exact PDE. Spatial discretization AND angular substep time
integration differ (Q1/CN versus sine Galerkin/exponential).

Reproduce from the repository root into fresh output locations:

```bash
python3 verification/figure9/prepare_full_metric_sine_source.py --cases --output /tmp/new-bfpn-full-metric-sine-cases-source
cmake -S verification/figure9 -B verification/figure9/build-full-metric-sine-cases -DSOURCE=/tmp/new-bfpn-full-metric-sine-cases-source -DCMAKE_BUILD_TYPE=Release
cmake --build verification/figure9/build-full-metric-sine-cases --target bfp_full_metric_solver -j 4
```

The PCG source/build is prepared with `prepare_pcg_fluka_source.py` as in
`../pcg_fluka_bone230/README.md`. Generate each operator by calling
`prepare_full_metric_sine_angle.build(case, output_base)` for the three
new cases; use this directory as output_base. Run each case/method with:

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_full_metric_case.py water100 galerkin --smoke
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_full_metric_case.py water100 galerkin
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_full_metric_case.py water100 pcg
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_full_metric_cases.py
```

Repeat for water230 and bone100. Existing outputs are protected from
overwrite. Full Galerkin source is archived here; PCG source is archived
under `../pcg_fluka_bone230/solver_source.tar.gz`.
