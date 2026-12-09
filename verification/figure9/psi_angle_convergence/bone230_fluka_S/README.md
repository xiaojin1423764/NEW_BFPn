# Bone230 angular refinement of integrated ψ₁ and ψ₂

This probe keeps the locked bone230 FLUKA-S(E) calculation path and changes
only the angular grid (5×5, 11×11, 21×21). All three runs use 500 depth
steps to 10 cm, the original 0.02 cm step, 14×14 lateral cells, 500 energy
groups, the same centered-FD/DST-I angle method, source, stopping table,
binary and dose settings. The original 11×11 baseline run is untouched.

The solver's `--save-energy-moments` writes `psi1_integral` and
`psi2_integral` for each depth and energy group. These are the primary plus
secondary DG energy coefficients integrated over lateral and angular
coordinates with the solver's projected angular weight. For a component
Ψ, the relative change between grids a and b is

`sum_{depth,energy} |Ψ_a - Ψ_b| / sum_{depth,energy} |Ψ_21|`.

The denominator is held fixed across both comparisons. The 10 cm row uses
only the final depth. All values below are percentages.

| Component | Scope | 5→11 change | 11→21 change | Ratio |
|---|---|---:|---:|---:|
| ψ₁ | 0–10 cm, all energy groups | 0.427% | 0.116% | 0.271 |
| ψ₂ | 0–10 cm, all energy groups | 0.652% | 0.184% | 0.282 |
| ψ₁ | 10 cm | 1.482% | 0.418% | 0.282 |
| ψ₂ | 10 cm | 2.730% | 0.802% | 0.294 |

At all 500 sampled depths, the 11→21 absolute energy-group sum is smaller
than the 5→11 sum for both coefficients. The [depth plot](psi_angular_change.pdf),
[exact table](psi_angular_change.csv) and [summary](summary.json) record
the comparisons.

**Interpretation.** The integrated ψ₁ and ψ₂ values show a shrinking
successive-grid difference. This is evidence of angular convergence for
those integrated quantities over the first 10 cm. It is not an absolute
error measurement: FLUKA dose files contain no ψ₁/ψ₂ reference, and
integration can conceal local differences in phase space. Pointwise ψ₁/ψ₂
convergence and behavior near the 230 MeV Bragg peak remain unmeasured here.

Reproduce from the repository root (each runner refuses to overwrite an
existing angle directory):

```bash
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/run_psi_angle_probe.py 5
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/run_psi_angle_probe.py 11
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/run_psi_angle_probe.py 21
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/analyze_psi_angle_probe.py
```
