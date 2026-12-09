# Full projected Boltzmann solver

This directory separates two different results that must not be conflated:

- `reproduce_figure9.py` reproduces Figure 9 from the archived small-angle GPU
  solver outputs. It is a code-structure and output-interface baseline.
- `full_metric_solver.py` solves the full projected equation shown in
  `../assets/5b17e9abf81054c0709c02e767a2ba4.jpg` on a correctness-oriented CPU grid.
- `cuda/` contains the CUDA Q1-PCG angle replacement and a non-invasive target
  that overlays the projected energy/source/IDD weights onto the paper solver.

The new reference path implements the complete projected angular metric,
including `q = 1 + u^2 + v^2`, the `uv` mixed derivative, the weighted CN
system, projected source/input weights, and the `q^(-3/2)` IDD quadrature.
It does not call FLUKA and does not substitute the small-angle DST operator.

The angular operator follows corrected report equations (68)-(72): bilinear
`Q1` elements, `2x2` Gauss--Legendre quadrature, simultaneous assembly of all
three metric coefficients, homogeneous-Dirichlet elimination, and row-sum
mass lumping. Thus `D_G = -K_G / (du*dv)` is symmetric negative definite by
construction. No face-wise mixed-coefficient sampling or posterior matrix
symmetrization is used.

## Reproduce report Figure 9

```bash
MPLCONFIGDIR=/tmp/mplconfig python3 reproduce_figure9.py
```

The script verifies the regenerated metrics against the report archive with an
absolute tolerance of `1e-13`.

## Run the full-metric reference

```bash
MPLCONFIGDIR=/tmp/mplconfig python3 full_metric_solver.py \
  --material water --energy 100 --nx 120 --ng 48 --nu 9 --nv 9
```

Outputs follow the existing solver convention:

- `idd_output.txt`: primary IDD;
- `idd_total_output.txt`: primary plus first-scatter IDD;
- `idd_full_metric.png/pdf`: normalized curves;
- `angular_operator_diagnostics.txt`: symmetry and definiteness checks.

The published paper does not provide the tabulated full catastrophic kernel
`sigma_c,s`. Consequently, the default is primary-only. The optional
`--secondary-fraction` activates a deliberately simple nearest-lower-energy
test kernel to exercise source coupling; its output is a numerical test and
must not be presented as a physical reproduction of Figure 9.

## Tests

```bash
python3 -m unittest -v test_full_metric_solver.py
```

The tests check the nine-point structure, angular symmetry/definiteness,
second-order convergence for a full-metric manufactured solution, weighted-CN
SPD, downward energy transport, and a complete finite Strang step.

## CUDA solver

See `cuda/README.md`. The integrated executable preserves the paper code's
state layout and CLI, but changes every supported operator required by the
displayed equation: angle-local energy matrices, projected catastrophic source,
full-metric angular diffusion, projected normalization, and IDD quadrature.
Paper-only streaming/lite/legacy paths are rejected rather than silently
running a mixed equation.

## Spherical domain

`spherical_solver.py` uses the same full-metric CPU operators in a rigid beam
frame, with an absorbing sphere and global A-to-B depth scoring. The independent
CUDA builder and two-incidence runner are documented in
[the spherical experiment](../../../verification/sphere/README.md).
