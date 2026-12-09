# Water full transport: centered FD/DST-I and FLUKA stopping

Both water100 and water230 use 2000 depth steps, 500 energy groups,
11x11 angular nodes and 14x14 lateral cells. Water100 runs to 10 cm
(dx=0.005 cm); water230 runs to 40 cm (dx=0.02 cm).

The angular operator is the zero-boundary five-point centered Laplacian
diagonalized with DST-I, advanced by Crank–Nicolson. It uses the water
composition and density 1 g/cm3. The angular coefficient is calculated
from the same screened Rutherford formula and constants as the solver.
Both psi1 and psi2 use this angular step. The generated matrices were
checked against a direct nodal CN solve (maximum difference <1.4e-15).

Both primary and secondary energy operators use the unrestricted FLUKA
PWATER stopping table exported in `verification/figure9/fluka_unrestricted_stopping/water/`. The table covers 1–260 MeV; no extrapolation is
used. All 501 applied primary/secondary energy-face values are checked
against the table. T(E), loss, source tables, weak source projection,
initial spectrum and dose scores follow the original 11x11 water runs.
The original reference comparisons and the bone baseline remain available.

Outputs for each case are under `water100/angle11/fluka_S/` and
`water230/angle11/fluka_S/`. Each run records the command, input hashes,
source and binary hashes, angular operator and stopping-table hashes,
status, log and dose audit. Short checks are under `angle11/smoke/`.
`pipeline.log` records sequential water230, water100 and analysis steps.

Analysis generates `water_idd_dst_fluka_S.pdf` (two pages), individual
case PDF/PNG files, normalized curve CSVs, `comparison_metrics.csv` and
`summary.json`. Primary display uses the continuous score at both
energies; total uses primary_material + secondary_material. Displayed
curves are clipped at zero and individually peak normalized, with no
depth shifts. Original Q1+PCG 11x11/21x21 curves are included for context;
this comparison changes both the angle method and S(E).

Build from the repository root into a fresh source/build directory:

```bash
python3 verification/figure9/prepare_fluka_stopping_source.py --output /tmp/new-bfpn-water-dst-source
patch --batch -d /tmp/new-bfpn-water-dst-source -p0 -i /home/xiaojin/projects/github/new-bfpn/verification/figure9/centered_fd_water.patch
cmake -S verification/figure9 -B verification/figure9/build-water-dst -DSOURCE=/tmp/new-bfpn-water-dst-source -DCMAKE_BUILD_TYPE=Release
cmake --build verification/figure9/build-water-dst --target bfp_full_metric_solver -j 4
```

Generate operators and run (existing outputs are protected from overwrite):

```bash
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/prepare_water_dst_angle.py 100
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/prepare_water_dst_angle.py 230
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_water_dst.py 230
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/run_water_dst.py 100
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_water_dst.py
```

The 41x41 bone psi-order process was temporarily paused in memory while
these two water jobs run. `resume_psi_after_water.py` resumes it automatically
when the water pipeline exits, including on a pipeline failure. The pause
is not a disk checkpoint. State is recorded in `psi_pause_status.json`.
