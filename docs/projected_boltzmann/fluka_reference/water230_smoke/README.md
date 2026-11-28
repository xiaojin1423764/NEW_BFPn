# FLUKA water-230 MeV reference smoke run

This directory contains a minimal FLUKA reference for the homogeneous water
case used by the projected Boltzmann calculation.  The FLUKA longitudinal
coordinate `z` is the reported depth `x`; the transverse `x,y` region is an
8 cm by 8 cm slab.  The run uses the same beam card generated from
`2504.00340v1.pdf` and 4000 depth bins of width 0.01 cm.

`DoseTot` (`fort.51`) scores the all-particle dose.  `DosePrim` (`fort.52`)
uses `AUXSCORE USRBIN BEAMPART` and is the primary-particle diagnostic.  Thus
the two curves provide a practical IDD check for the primary term in Eq. (112)
and the total Eqs. (112)+(113); their difference is a secondary-dose
diagnostic.  This is an IDD reference, not a sampled six-dimensional phase
space solution of Eq. (111).

The five cycles contain 500,000 histories in total.  They were merged with
`usbsuw` and read with `usbrea`.  Regenerate the parsed curves with:

```bash
PYTHONPATH=/home/xj/BFPn_GPU_Solver/scripts python3 - <<'PY'
from pathlib import Path
from process_fluka_paper_outputs import parse_usrbin_lis, write_idd
root = Path("docs/projected_boltzmann/fluka_reference/water230_smoke")
for unit, name in ((51, "total"), (52, "primary")):
    depth, idd, error = parse_usrbin_lis(root / f"water230_idd_fort{unit}_sum.lis")
    write_idd(root / f"water230_fluka_{name}_idd.txt", depth, idd, error)
PY
```

Generate the comparison figure and metrics with:

```bash
MPLCONFIGDIR=/tmp/mpl_fluka_compare \
  python3 docs/projected_boltzmann/fluka_reference/compare_water230_fluka.py
```

The resulting `water230_solver_fluka_metrics.csv` gives the peak and 90/20%
falloff locations.  In this run, the FLUKA peak is 32.555 cm (about 0.2%
statistical error at the peak); the solver peaks are 32.48 cm for primary and
32.42 cm for total.  The Bragg-peak widths are close, while the solver has a
larger normalized entrance dose.  The integrated secondary fractions are
about 10.9% for FLUKA and 11.4% for the solver.
