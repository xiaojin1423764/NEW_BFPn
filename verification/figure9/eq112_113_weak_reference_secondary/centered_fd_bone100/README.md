# Bone100 at 11x11 with FLUKA stopping

The completed `angle11/fluka_S` run is the fixed bone100 comparison baseline;
see the [bone baseline lock](../../BONE_BASELINE.md).

## Results

Both controlled runs completed 2000 steps to 10 cm. The [full primary and
total IDD comparison](idd_angle11_fluka_stopping.pdf) shows the Bragg peak
and distal edge, with no depth or amplitude fitting. Values below are
relative to the archived FLUKA bone100 IDD. MAE and RMSE are percentage
points after clipping negative doses to zero and normalizing each curve
to its own peak.

| Component | Stopping | R80 - FLUKA / mm | Plateau MAE / RMSE | 0–10 cm MAE / RMSE |
|---|---|---:|---:|---:|
| Primary | Original S(E) | +0.794 | 0.504 / 0.813 | 1.457 / 5.236 |
| Primary | FLUKA S(E) | +0.025 | 0.183 / 0.255 | 0.187 / 0.482 |
| Total | Original S(E) | +0.772 | 0.703 / 0.876 | 1.447 / 5.023 |
| Total | FLUKA S(E) | +0.005 | 0.665 / 0.829 | 0.361 / 0.631 |

The same PBONE stopping table reduces the full-solver bone100 range offset
by 0.769 mm for primary and 0.768 mm for total. The remaining total
normalized plateau error is 0.665 pp MAE; the near-zero R80 difference
does not settle other model or spatial convergence questions. Exact
metrics, normalized curves and comparison convention are recorded in
`comparison_metrics.csv`, `idd_angle11_normalized.csv` and
`comparison_summary.json`.

This experiment repeats the archived bone100 setup (10 cm, 2000 depth
steps, 14x14 lateral cells and 500 energy groups) with the centered-FD
DST-I angle operator on an 11x11 angular grid. The operator is generated
for the bone100 depth step, 0.005 cm. Two runs use the same independent
binary and operator: original paper S(E), then the unrestricted FLUKA
PBONE S(E) measured for the same material in the bone230 audit. The
table covers 1–260 MeV, including the 100 MeV beam energy. All other
physics and scoring settings are held fixed. The archived 230 MeV
secondary source table is reused, as in the original bone100 baseline.

The initial attempt with the bone230 angular binary stopped at the
explicit 0.02 cm depth-step guard; its log is kept under
`angle11/failed_dt_guard_original_S/`. A separate source patch changes
that guard to 0.005 cm for this run.

## Reproduction

From the repository root:

```bash
python3 verification/figure9/prepare_fluka_stopping_source.py --bone100 --output /tmp/new-bfpn-fluka-stopping-bone100-source
cmake -S verification/figure9 -B verification/figure9/build-fluka-stopping-bone100 -DSOURCE=/tmp/new-bfpn-fluka-stopping-bone100-source -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build verification/figure9/build-fluka-stopping-bone100 --target bfp_full_metric_solver -j2
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/prepare_centered_fd_angle.py --angle 11 --dt 0.005 --output /tmp/new-bfpn-centered-fd-angle/bone100_n11.bin
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_fluka_stopping_bone100.py original_S
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_fluka_stopping_bone100.py fluka_S
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_fluka_stopping_bone100.py
```

The runner refuses to overwrite a run with an existing status file.
Per-run manifests record input, binary, operator and FLUKA table hashes.
The FLUKA run additionally writes a stopping-face audit, checked against
the CSV at all 501 energy faces. The maximum interpolation mismatch was
7.11e-15 MeV/cm. Both primary and secondary stopping arrays agree
exactly at those faces.
