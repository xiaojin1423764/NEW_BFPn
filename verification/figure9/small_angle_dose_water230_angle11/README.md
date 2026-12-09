# Water230: q=1 only in dose, unchanged full-metric psi

Grid: 2000 depths, dx=0.02 cm, 500 energy groups, 14x14 transverse cells, 11x11 angular nodes.

The new diagnostic kernel reads the same in-memory primary/secondary psi as the full score. All energy, angular, spatial and source transport code remains unchanged. The original score kernel remains intact.
Only sqrt(q) in the dose energy operator and q^-3/2 in its angular quadrature are replaced by 1. Their product q^-1 is thus replaced by 1. Angular nodes and angular integration are retained; psi is neither evaluated only at the central node nor rescaled.

Full replay matches every original dose-audit column and both saved psi energy moments exactly.

## Errors against FLUKA

MAE/RMSE are in percentage points, all 2000 solver depths over 0-40 cm. Each curve is clipped at zero and independently peak normalized; no depth shift.

| Component | Score | MAE (pp) | RMSE (pp) | Raw peak change (%) |
|---|---|---:|---:|---:|
| primary_eq108 | full_angular | 3.417957 | 4.063248 | +0.000000 |
| primary_eq108 | small_angle_score_only | 3.061640 | 3.670959 | +1.830596 |
| secondary_eq109 | full_angular | 50.843068 | 58.920351 | +0.000000 |
| secondary_eq109 | small_angle_score_only | 51.011783 | 59.088560 | +1.763404 |
| total_eq108_109 | full_angular | 0.741452 | 0.920582 | +0.000000 |
| total_eq108_109 | small_angle_score_only | 1.067638 | 1.265527 | +1.821386 |
| primary_continuous | full_angular | 1.344872 | 1.551306 | +0.000000 |
| primary_continuous | small_angle_score_only | 1.668416 | 1.880058 | +1.839538 |

Strict Eq.10.8 primary retains catastrophic loss; primary_continuous is an auxiliary score matching the earlier report convention. Do not compare these two primary definitions as the same quantity.
The secondary FLUKA reference is total minus primary, not a separately identified collision-order tally.

## Artifacts

- idd_comparison.pdf: normalized strict primary/total, secondary/continuous, normalized changes, raw IDD and MAE/RMSE table.
- idd_curves.csv: raw and normalized solver curves plus interpolated references.
- metrics.csv / summary.json: metrics and validation.
- source.patch: isolated diagnostic-only changes.

## Reproduce

```bash
verification/figure9/venv/bin/python verification/figure9/run_small_angle_dose_audit.py --output /path/to/new/output
verification/figure9/venv/bin/python verification/figure9/analyze_small_angle_dose_audit.py --output /path/to/new/output
```
