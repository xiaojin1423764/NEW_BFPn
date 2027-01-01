# Water230: split elastic angular operator for Eq. (4)

This primary-only experiment builds a separate solver from the archived phase-audit source. It keeps the Water230 cuboid transport inputs, the paper's `T(E)`, and the original `sigma101` table. The energy of each proton stays unchanged during the angular substep; the energy jump and secondary transport are off. `--primary-dose-exclude-loss` selects the archived continuous primary dose convention without changing the transport loss term.

The existing Fokker–Planck step uses the moment of only the screened Rutherford kernel below the cutoff. One explicit-in-angle collision operator above the cutoff is applied for half a depth step on either side of that Fokker–Planck step. The input to the angular matrix is the code's projected state `F = mu * psi`; multiplying by the solver's angular quadrature weight gives longitudinal current. Incoming rates use `1/mu`, and the same transition transfers that current out of one angle and into another. `F` and its energy slope use the same matrix. The outermost angular cells cover up to the original finite forward chart edges. Forward directions outside the chart and backward directions are separate absorbing states in this test; they are counted as angular leakage, not local dose or nuclear inelastic losses.

The fixed-energy matrices use a deterministic midpoint quadrature uniform in azimuth and inverse `1-cos(theta)`. The same small screening parameter as in the archived diffusion coefficient is used; the cubic screening expansion is guarded by `b/(1-cos(cutoff)) <= 4e-4`. Angular probabilities are normalized over the entire sphere to the analytic integrated rate before splitting the two exits. This does not normalize escaped particles back into the chart. The nonnegative transition over each half step is obtained by uniformization. Initialization verifies conservation including the two exits; the runtime ledger compares the predicted exits against the change in actual forward current for each hard substep. This CUDA prototype is intentionally scoped to the primary full-memory strict path and up to 121 angular nodes.

Run from repository root after restoring the phase and crossing audit archives:

```bash
python3 verification/figure9/eq4_elastic_split/run.py split15 --build
python3 verification/figure9/eq4_elastic_split/report.py split15
python3 verification/figure9/eq4_elastic_split/run.py recovery180 --cutoff 180 --depth 6
```

The 180° endpoint uses the old angular operator without a hard transfer. The first comparison uses 15° as an algorithm split, not a parameter fit to FLUKA. This is an operator test using one differential cross section; it cannot by itself isolate the difference between that cross section and the full FLUKA scattering model, or test recoil energy loss. Outputs are placed in `verification/figure9/results/water230-eq4-elastic-split/`.

The 15° run completed through 34 cm at 500 energy groups and 11×11 angular nodes. At 20 cm the fraction of forward-primary current beyond 20° changed from 0.117% to 0.173% (FLUKA 0.982%). At 32.56 cm the excess primary current increased from 5.035 to 5.510 percentage points of the incident population. The 0–34 cm peak-normalized primary IDD MAE/RMSE increased from 1.541/1.632 to 1.669/1.773 percentage points; the raw peak bias increased from +6.17% to +6.55%. The 180° control reproduced the archived continuous primary IDD and number ledgers exactly through 6 cm. The worst hard-step particle balance residual was below `2e-15` of the incident current. See `split15/comparison.json` and `split15/water230_eq4_split_comparison.pdf` in the result directory.
