# Bone230: angular convergence using paper Eq. (25)

The paper [2504.00340v1, section 4.1, page 18](../../../../docs/projected_boltzmann/references/2504.00340v1.pdf)
defines its errors using the DG energy coefficients integrated over
`y,z,u,v`, then sums their absolute differences over depth and energy.
Here the angular grid is refined instead of depth/energy:

`error_l(N,M) = sum_{s,g} |Psi_l,N(s,g) - Psi_l,M(s,g)| * dx * dE`,

where `Psi_l = integral psi_l dy dz du dv`. The diagnostic reports the
primary-plus-secondary coefficients. The labels ψ₁ and ψ₂ denote the two
DG energy coefficients, not the primary and secondary particle populations.
The integral has no extra projected angular weight; y/z use the baseline's
trapezoidal quadrature. Output uses 17 significant digits.

The spacings are `h11=2/12`, `h21=2/22`, `h41=2/42`; they are not an exact
halving sequence. Under a leading error `C*h^p`, the observed order solves

`error(11,21)/error(21,41) = (h11^p-h21^p)/(h21^p-h41^p)`.

For p=2 the expected ratio is 3.25390625. An observed order is a
self-convergence measurement under this leading-error model, not an error
against a known exact solution or FLUKA dose.

## Setup

- Bone230, FLUKA PBONE stopping for both particle populations, the locked
  source/cross-section tables and beam parameters.
- 11×11, 21×21, 41×41 angular interior nodes, centered FD with DST-I/CN.
- 8×8 lateral cells on the same 8×8 cm domain, 500 energy groups on
  1–260 MeV, dx=0.02 cm, dE=0.518 MeV. Every angular grid uses this same
  lateral grid. This diagnostic lateral grid differs from the locked
  14×14 dose baseline to fit the 41×41 full solver on the available GPU.
- Separate 500-step (10 cm) and 2000-step (40 cm) runs. Each completed
  run has a status file, manifest, input/operator/binary hashes, and
  `energy_moments.txt` with 500 rows per depth step.

## Completed 10 cm results

| Coefficient | error(11,21) | error(21,41) | Ratio | Observed p |
|---|---:|---:|---:|---:|
| ψ₁ | 0.0115551884 | 0.00337737790 | 3.42135 | 2.08117 |
| ψ₂ | 0.00258101800 | 0.000755909110 | 3.41446 | 2.07791 |

The [10 cm table](eq25_angular_order_500.csv),
[summary](summary_500.json), and [plot](eq25_angular_order_500.pdf) include
additional 2 and 6 cm integration limits. The full-depth calculation is
stored separately in the `steps2000` run directories. The 11×11 and 21×21
40 cm runs are complete; the 41×41 40 cm run is paused.

## Pause and reboot

The user requested a pause before reboot. The 41×41 2000-step solver
(PID 155599, parent runner 155598) is suspended with SIGSTOP. Its last
completed log message is step 700 (14 cm); it may have been partway through
a later step. Process identity and the existing files' hashes are saved in
`n41_ny8_steps2000/pause.json`; status remains `complete=false`.

**This solver has no disk restart checkpoint.** The in-progress ψ state and
unwritten moment history remain in process/device memory and will be lost
on reboot. The moment tables are integrated diagnostics, not full
phase-space restart states. The completed 11/21 full-depth runs and all
three 10 cm runs are saved on disk and survive reboot.

Before a reboot, the existing process can be checked or resumed with:

```bash
python3 verification/figure9/resume_psi_order.py --check
python3 verification/figure9/resume_psi_order.py
```

After a reboot, the incomplete 41×41 full-depth run needs to start from
depth zero. Preserve/rename `n41_ny8_steps2000` before rerunning
`run_psi_order.py 41 --steps 2000 --lateral 8`, because the runner refuses
to overwrite a directory. Then run `analyze_psi_order.py` to obtain the
full-depth order. It has not yet been measured.

## Implementation and checks

`psi_angle_order.patch` is applied after `centered_fd_angle.patch` and
`fluka_stopping_table.patch` to an isolated source tree. It replaces the
dense angle-step matrix by its mathematically identical separable DST-I
application, enabling more than 1024 angular nodes. It also omits the
unused dense secondary angular kernel in the weak-source path (the actual
operator uses its sparse kernel), and adds the unweighted Eq. (25)
integral. Both energy coefficients use the same angle update.

The compact step agrees with the original dense step on random 11/21
inputs to 3e-15. Ten-step full solver primary/total dose comparisons agree
to floating point precision (total maximum differences 1.14e-13 at 11 and
7.11e-14 at 21). The 11/21 full-run first 500 steps exactly reproduce the
separate 500-step moment outputs. All completed runs have finite moments.
The original baseline lock still verifies.

At 41×41 the existing secondary angular source builder reports 321
fallback rows and 4 nonfinite/negative evaluations replaced by zero before
row normalization; 11/21 report zero for both. Final probability closure
is within 3.22e-15. This is part of the current algorithm, and the measured
order includes its effect; the result does not isolate the angle-diffusion
operator from source discretization.

## Reproduction

From the repository root, using unused source/output directories:

```bash
python3 verification/figure9/prepare_psi_order_source.py --output /tmp/new-bfpn-psi-angle-order-source
cmake -S verification/figure9 -B verification/figure9/build-psi-angle-order -DSOURCE=/tmp/new-bfpn-psi-angle-order-source -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build verification/figure9/build-psi-angle-order --target bfp_full_metric_solver -j2
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/prepare_compact_psi_angle.py 11
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/prepare_compact_psi_angle.py 21
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/prepare_compact_psi_angle.py 41
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/run_psi_order.py 11 --steps 2000 --lateral 8
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/run_psi_order.py 21 --steps 2000 --lateral 8
OPENBLAS_NUM_THREADS=1 python3 verification/figure9/run_psi_order.py 41 --steps 2000 --lateral 8
OPENBLAS_NUM_THREADS=1 verification/figure9/venv/bin/python verification/figure9/analyze_psi_order.py
```

Use `--steps 500` for each runner and analyzer to reproduce the 10 cm
experiment. The runner refuses to overwrite existing directories.
