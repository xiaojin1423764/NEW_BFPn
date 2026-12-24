# Water230 FLUKA deposition by secondary birth cohort

The joint-source solve transports directly produced protons from inelastic
reactions of original beam protons (FLUKA code 101), above the 1 MeV birth
threshold and inside the gnomonic chart. Comparing that population to all
FLUKA non-primary protons combines several different birth cohorts. This
replay uses the same three FLUKA source-study seeds and the same water slab
to isolate the population that the joint-source solve can inject.

The event hook records the latest primary 100/101 interaction at its scored
location. The stack hook tags only a newly pushed proton matched by primary
history and position to an event with code 101. All new particles from later
interactions start without the direct-birth tag. A surviving continuation
keeps its tag. Each confirmed direct proton goes to exactly one cohort:

1. At least 1 MeV, positive forward direction cosine, and `|u|, |v| <= 1`.
2. At least 1 MeV and backward.
3. At least 1 MeV and forward, outside the chart.
4. Below 1 MeV at birth, irrespective of direction.

The tag describes the direction at birth; the FLUKA proton can subsequently
scatter out of the angular chart. These are full local deposition scores for
protons, filtered using `AUXSCORE PROTON` and the existing `USRBIN DOSE`
geometry. The selected FLUKA protons are followed to the usual FLUKA threshold,
even if they later fall below the solver's 1 MeV cutoff. Consequently, the
matched curve isolates source coverage but still reflects transport, cutoff,
and scoring differences. Compare it primarily to the model's continuous
secondary score. The model's secondary energy-removal score in the output
is an additional comparison; it includes catastrophic removal.

The runner checks the nuclear events, stack records, and track starts against
the original replay, and checks the tag for every direct birth against a
separate reconstruction from its logged coordinates, direction, and energy.
The four direct-proton scores must sum to the direct-proton union scorer;
that union plus the remaining-proton scorer must sum to the unfiltered
proton scorer. Subtracting `BEAMPART` from the remaining-proton scorer measures
all other proton origins. The comparison rebins individual seed realizations
to 0.02 cm before estimating means and seed variability.

From `verification/figure9`:

```sh
work=results/water230-chart-deposition-20261215
OPENBLAS_NUM_THREADS=1 venv/bin/python run_water230_chart_deposition.py "$work/pilot" --pilot
OPENBLAS_NUM_THREADS=1 venv/bin/python run_water230_chart_deposition.py "$work/full"
OPENBLAS_NUM_THREADS=1 venv/bin/python compare_water230_chart_deposition.py "$work"
```

Use a fresh experiment directory to replay the calculation. The source files,
native FLUKA scorers, and per-seed verification logs are in `full/`. The matched
comparison, separate cohorts, and metrics are in `analysis/`.

## Result

The three verified seeds cover 600,000 histories and 269,842 matched new
proton tracks. In the matched birth cohort, FLUKA deposits 11.567 MeV per
incident proton (seed standard error 0.038). The joint solver's continuous
secondary score is 11.655 MeV, 0.76% higher. The all-depth absolute
MAE/RMSE are 0.00455/0.00612 MeV/cm for the matched comparison, versus
0.174/0.198 MeV/cm when the same solver curve is compared with all FLUKA
non-primary protons. At the 32.53 cm Bragg-peak bin, the solver score is
0.07480 MeV/cm and matched FLUKA is 0.07649 ± 0.00276 MeV/cm (seed SE).

The integrated FLUKA non-primary-proton score is 18.617 MeV per incident
proton. The gap to the model is explained by 3.584 from forward but
out-of-chart births, 0.854 from backward births, 0.009 from births below
1 MeV, and 2.603 from other proton origins, offset by the model's 0.088 MeV
excess within the matched cohort. These numbers are local dose scores,
not the kinetic energy at birth. This result checks conditional secondary
transport on the 11×11 grid and does not test angular grid convergence.
