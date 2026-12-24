# Water230: how the angle solver changes the Bragg peak

[Latest coupled 11×11/21×21 peak budget: stopping, spectrum and crossing count](full_joint_attribution.md).

Isolated runs use original primary energy/S/T/loss and Q1/CN/PCG angle implementation, Nx2000 Ng500. Transverse transport and secondary are disabled; Ny=Nz=1, lateral initial state normalized. No physical inputs are fitted.
Flat-energy control replaces explicit sqrt(q) in primary energy evolution AND matching material score by 1. Full angular metric, J quadrature and angular solver remain unchanged. This is a mechanism control, not a physical correction.
The no-angle controls retain the same discretized central incident beam. The angle-substep control uses two dt/2 CN angle updates within each unchanged outer depth step.
Recorded J and q^-1 primary P1 moments use signed values. Energy bands in stage tables select cell centers; exact band endpoint splits are not claimed.
Standalone angular experiment evolves the discrete angle generator exactly in time for a fixed 230 MeV coefficient and a discrete delta; it is not a slowing-down proton trajectory.
The Python angular stiffness/weight assembly is independently checked against C++ dumped geometry at all 11/21/41 nodes.
Small-angle Gaussian kurtosis=2 is an explanatory guide, not the exact full-metric finite-domain solution. Nonzero initial r4 rate on a delta measures the discrete angular jump size; it should vanish with h.
Reduced runs isolate primary energy-angle coupling; they do not quantify all secondary/source/angular-quadrature/transverse-escape changes in the full Figure9 calculation.

| Case | Peak | Peak depth (cm) | FWHM (mm) |
|---|---:|---:|---:|
| n11_full | 18.804753504 | 32.5600 | 30.910262 |
| n21_full | 19.149284929 | 32.5600 | 29.309315 |
| n41_full | 19.283650229 | 32.5600 | 28.735318 |
| n11_flat_energy | 19.281826071 | 32.6200 | 28.512966 |
| n21_flat_energy | 19.281923436 | 32.6200 | 28.512578 |
| n41_flat_energy | 19.281894044 | 32.6200 | 28.512655 |
| n11_full_no_angle | 19.291430995 | 32.6200 | 28.483039 |
| n41_full_no_angle | 19.291430995 | 32.6200 | 28.483039 |
| n41_full_sub2 | 19.283159074 | 32.5600 | 28.736925 |

## Exact-time discrete angular diffusion at fixed 230 MeV, 32 cm

| N | Mean r2 | Mean r4 | Radial kurtosis | Initial r4 rate | CN L1 error vs exact time |
|---|---:|---:|---:|---:|---:|
| 11 | 0.00447989412 | 0.000253879391 | 12.650041 | 6.44229614e-06 | 1.89485590671487e-10 |
| 21 | 0.00445745411 | 0.00010312731 | 5.190389 | 1.90628015e-06 | 4.4556623915482914e-09 |
| 41 | 0.00445053011 | 5.71879738e-05 | 2.887229 | 5.22153647e-07 | 5.504338772349116e-08 |
| 81 | 0.00444859649 | 4.44070738e-05 | 2.243914 | 1.36918955e-07 | n/a |

## Accumulated excess path at fixed 230 MeV over 32 cm

Exact-in-time augmented moment equations for integral (sqrt(q)-1) dx. This diagnostic keeps energy fixed; it isolates angular discretization of path fluctuations.

| N | Mean excess path (cm) | Excess path standard deviation (cm) |
|---|---:|---:|
| 11 | 0.0352965651 | 0.134905151 |
| 21 | 0.0354042274 | 0.0778881646 |
| 41 | 0.0354383817 | 0.0477717736 |
| 81 | 0.0354480011 | 0.0349534975 |

## Interpretation

With no transverse transport or secondary/source, refining the angle grid still raises the primary peak. Without angle evolution, both grids give identical curves. Suppressing sqrt(q) only in energy evolution and its matching score removes almost all angular-grid dependence.
The coarse angular operator produces a strongly non-Gaussian distribution with a large center and sparse long angular jumps: the second moment is nearly converged while the fourth moment and accumulated path variance are much larger. Via sqrt(q), this produces spurious dispersion of energy-loss histories and broadens/lowers the coarse-grid Bragg peak.
This is a spatial angular-resolution mechanism present even with exact time evolution, not a PCG residual failure. Two angle CN substeps have a much smaller effect on the peak than 11->41 angular refinement.
This evidence argues for resolving the narrow incident/transported angular distributions, or a validated more accurate angular representation, while retaining geometric energy coupling. Setting q=1 is only a control and is not a physical fix.

Artifacts: angle_peak_mechanism.pdf, peak_metrics.csv, profiles.csv, angle_stage_changes.csv, isolated_angle_moments.csv.

Reproduce: `verification/figure9/venv/bin/python verification/figure9/run_angle_peak_mechanism.py` then `verification/figure9/venv/bin/python verification/figure9/analyze_angle_peak_mechanism.py`.
