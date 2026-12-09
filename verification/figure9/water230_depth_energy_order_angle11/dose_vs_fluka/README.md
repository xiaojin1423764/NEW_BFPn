# Water230 PCG11: dose errors vs FLUKA

Full interval: 0<x<=40 cm; plateau: 0<x<6 cm, also restricted by reference proximal half maximum and >10% reference dose.
Clip negatives and independently normalize each curve by its native-grid peak; no depth shift.
Main sampling uses identical 500 coincident depth nodes (0.08,...,40 cm); native-node metrics also supplied.
Total = primary_material + secondary_material (Eq.10.8+10.9). Primary continuous matches earlier primary-report convention.
Secondary reference is FLUKA total minus primary, independently peak-normalized; not a separate transport-order tally.

Errors below use the same 500 depth nodes for all cases. Units: percentage points (pp).

| Direction | Nx | Ng | Component | Full MAE | Full RMSE | Plateau MAE | Plateau RMSE |
|---|---:|---:|---|---:|---:|---:|---:|
| depth | 1000 | 500 | total | 0.633341 | 0.825275 | 1.365523 | 1.512320 |
| depth | 1000 | 500 | primary_eq108 | 3.581629 | 4.235784 | 4.988619 | 5.180665 |
| depth | 1000 | 500 | secondary_eq109 | 50.787676 | 58.890080 | 40.311919 | 40.893250 |
| depth | 1000 | 500 | primary_continuous | 1.206205 | 1.416989 | 1.288315 | 1.292828 |
| depth | 2000 | 500 | total | 0.738506 | 0.916211 | 1.524703 | 1.657042 |
| depth | 2000 | 500 | primary_eq108 | 3.418215 | 4.065099 | 4.802383 | 4.998822 |
| depth | 2000 | 500 | secondary_eq109 | 50.840358 | 58.940255 | 40.313140 | 40.894573 |
| depth | 2000 | 500 | primary_continuous | 1.341132 | 1.547842 | 1.427570 | 1.431555 |
| depth | 4000 | 500 | total | 0.768736 | 0.946906 | 1.568876 | 1.696800 |
| depth | 4000 | 500 | primary_eq108 | 3.375062 | 4.019811 | 4.752385 | 4.950062 |
| depth | 4000 | 500 | secondary_eq109 | 50.854997 | 58.954638 | 40.313502 | 40.894965 |
| depth | 4000 | 500 | primary_continuous | 1.380040 | 1.586986 | 1.467881 | 1.471732 |
| energy | 500 | 500 | total | 0.554999 | 1.008053 | 1.058800 | 1.216398 |
| energy | 500 | 500 | primary_eq108 | 4.023544 | 4.696734 | 5.404108 | 5.587428 |
| energy | 500 | 500 | secondary_eq109 | 50.672869 | 58.774785 | 40.308948 | 40.890032 |
| energy | 500 | 500 | primary_continuous | 0.959432 | 1.425879 | 0.972087 | 0.978369 |
| energy | 500 | 1000 | total | 0.586022 | 1.056239 | 1.129045 | 1.289950 |
| energy | 500 | 1000 | primary_eq108 | 3.851055 | 4.522301 | 5.189077 | 5.376796 |
| energy | 500 | 1000 | secondary_eq109 | 50.658264 | 58.769487 | 40.301577 | 40.882495 |
| energy | 500 | 1000 | primary_continuous | 1.152871 | 1.623760 | 1.142743 | 1.147948 |
| energy | 500 | 2000 | total | 0.603179 | 1.083739 | 1.158949 | 1.319908 |
| energy | 500 | 2000 | primary_eq108 | 3.802913 | 4.475797 | 5.126640 | 5.315576 |
| energy | 500 | 2000 | secondary_eq109 | 50.658895 | 58.771566 | 40.301501 | 40.882415 |
| energy | 500 | 2000 | primary_continuous | 1.210222 | 1.690288 | 1.192475 | 1.197425 |

metrics.csv also contains native-depth-node errors, raw peak, peak position and R80 shift.
idd_and_errors.pdf contains IDD curves and total-dose error trends. No transport reruns or input changes.

## How to read depth self-convergence versus FLUKA error

The depth-refined IDD curves converge to each other while their distance to FLUKA grows. On the same 500 common depth nodes, the adjacent full-curve self-differences decrease from MAE/RMSE `0.185576/0.213176 pp` (Nx1000 vs 2000) to `0.049686/0.056922 pp` (Nx2000 vs 4000), an observed order near 1.90. Over those same grids, total-dose error against FLUKA increases from `0.633341/0.825275 pp` to `0.738506/0.916211 pp` and then `0.768736/0.946906 pp`.

Thus the 2000-step solution approaches a stable depth-discretized limit, but that limit is not moving toward FLUKA over the measured range. The Nx2000 metrics exactly match the angle-on Water230 11x11 baseline in `noangle_grid_dose/water230_partial/angle_on_off_comparison.csv`. These data argue against depth-step truncation as the explanation for the 11-to-21 angular-grid error growth. The depth sequence holds the angular grid at 11x11; it does not measure the joint depth/angular limit or prove the infinite-depth-step error. A pointwise Richardson-extrapolated dose curve can estimate the fixed-11x11 depth limit, after which angular refinement must be treated separately.

That pointwise estimate is now available in [fixed-11x11 depth-limit extrapolation](depth_limit_extrapolation.md). Extrapolating raw dose from Nx2000/Nx4000 and then applying the same clipping/peak normalization gives total MAE/RMSE `0.768860/0.946908 pp` under assumed p=2, compared with Nx4000 `0.768736/0.946906 pp`. Repeating with the measured global curve order p=1.901 gives `0.769815/0.947913 pp`. This makes a missed depth-step limit an unlikely explanation for the remaining FLUKA difference at this angular/energy resolution. It does not establish the joint angular/depth limit.
