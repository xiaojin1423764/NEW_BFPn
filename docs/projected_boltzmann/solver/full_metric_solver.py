#!/usr/bin/env python3
"""CPU reference solver for the full projected Boltzmann equation.

The implementation follows ``algorithm_for_projected_boltzmann_full.pdf``:

* symmetric Strang splitting E/2 -> T/2 -> A -> T/2 -> E/2;
* Crank--Nicolson for the energy and angular operators;
* MUSCL--Heun with automatic CFL subcycling for transverse transport;
* the full projected angular metric q and G with a symmetric Q1 weak form;
* projected q weights in energy/loss, source, particle normalization and IDD.

This is a correctness-oriented reference, not the production CUDA path.  Its
arrays and output files intentionally follow the Figure 9 solver conventions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import lu_factor, lu_solve


EPS = 1.0e-12


@dataclass(frozen=True)
class Grid:
    nx: int = 120
    ny: int = 5
    nz: int = 5
    ng: int = 48
    nu: int = 9
    nv: int = 9
    lx: float = 10.0
    ly: float = 8.0
    lz: float = 8.0
    lu: float = 2.0
    lv: float = 2.0
    emin: float = 1.0
    emax: float = 110.0

    def __post_init__(self) -> None:
        for name in ("nx", "ny", "nz", "ng", "nu", "nv"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if min(self.lx, self.ly, self.lz, self.lu, self.lv) <= 0.0:
            raise ValueError("domain lengths must be positive")
        if self.emax <= self.emin:
            raise ValueError("emax must exceed emin")

    @property
    def dx(self) -> float:
        return self.lx / self.nx

    @property
    def dy(self) -> float:
        return self.ly / self.ny

    @property
    def dz(self) -> float:
        return self.lz / self.nz

    @property
    def du(self) -> float:
        return self.lu / (self.nu + 1)

    @property
    def dv(self) -> float:
        return self.lv / (self.nv + 1)

    @property
    def de(self) -> float:
        return (self.emax - self.emin) / self.ng

    @property
    def energy(self) -> np.ndarray:
        return self.emin + (np.arange(self.ng) + 0.5) * self.de

    @property
    def u(self) -> np.ndarray:
        return -0.5 * self.lu + (np.arange(self.nu) + 1.0) * self.du

    @property
    def v(self) -> np.ndarray:
        return -0.5 * self.lv + (np.arange(self.nv) + 1.0) * self.dv

    @property
    def y(self) -> np.ndarray:
        return -0.5 * self.ly + (np.arange(self.ny) + 0.5) * self.dy

    @property
    def z(self) -> np.ndarray:
        return -0.5 * self.lz + (np.arange(self.nz) + 0.5) * self.dz


@dataclass(frozen=True)
class Element:
    z: int
    a: float
    weight: float


MATERIALS = {
    "water": (
        1.0,
        (Element(1, 1.0, 0.1111), Element(8, 16.0, 0.8889)),
    ),
    "bone": (
        1.757,
        (
            Element(1, 1.0, 0.042),
            Element(6, 12.0, 0.194),
            Element(7, 14.0, 0.040),
            Element(8, 16.0, 0.425),
            Element(11, 23.0, 0.001),
            Element(12, 24.0, 0.002),
            Element(15, 31.0, 0.092),
            Element(16, 32.0, 0.003),
            Element(20, 40.0, 0.201),
        ),
    ),
}


def mean_excitation_ev(z: int) -> float:
    if z == 1:
        return 19.0
    if z <= 13:
        return 11.2 + 11.7 * z
    return 52.8 + 8.71 * z


def material_coefficients(
    material: str,
    energy: np.ndarray,
    sigma_table_root: Path | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return density, S, T, sigma_tr and sigma_ct on energy centers."""
    if material not in MATERIALS:
        raise ValueError(f"unsupported material: {material}")
    density, composition = MATERIALS[material]
    proton_rest = 938.3
    electron_rest_ev = 0.51099895e6
    beta2 = energy * (energy + 2.0 * proton_rest) / (energy + proton_rest) ** 2
    beta2 = np.maximum(beta2, EPS)
    gamma2 = 1.0 / np.maximum(1.0 - beta2, EPS)

    stopping = np.zeros_like(energy)
    for element in composition:
        argument = np.maximum(
            2.0 * electron_rest_ev * beta2 * gamma2 / mean_excitation_ev(element.z),
            1.0 + EPS,
        )
        stopping += (
            element.weight
            * 0.307
            * (element.z / element.a)
            / beta2
            * (np.log(argument) - beta2)
        )

    electron_rest_mev = 0.51099895
    re_cm = 2.8179403262e-13
    avogadro = 6.02214076e23
    prefactor = 4.0 * np.pi * (re_cm * electron_rest_mev) ** 2 * avogadro
    straggling_weight = np.zeros_like(energy)
    for element in composition:
        i_mev = mean_excitation_ev(element.z) * 1.0e-6
        me_v2 = electron_rest_mev * beta2
        binding = 1.0 + 4.0 * i_mev / (3.0 * me_v2) * np.log(
            np.maximum(2.0 * me_v2 / i_mev, 1.0 + EPS)
        )
        straggling_weight += element.weight * (element.z / element.a) * binding
    straggling = prefactor * straggling_weight

    alpha = 1.0 / 137.0
    electron_mass = 9.10956e-31
    proton_mass = 1.673e-27
    c_light = 2.998e8
    e_charge = 1.6e-19
    eps0 = 8.8541878128e-12
    velocity = c_light * np.sqrt(beta2)
    gamma = 1.0 / np.sqrt(np.maximum(1.0 - beta2, EPS))
    momentum = gamma * proton_mass * velocity
    sigma_tr = np.zeros_like(energy)
    for element in composition:
        target_mass = element.a * proton_mass
        reduced_mass = proton_mass * target_mass / (proton_mass + target_mass)
        screening = element.z ** (2.0 / 3.0) * (alpha * electron_mass * c_light / momentum) ** 2
        screening = np.maximum(screening, EPS)
        logarithm = np.log((screening + 1.0) / screening) - 1.0 / (screening + 1.0)
        rutherford_length = (
            element.z
            * e_charge**2
            / (4.0 * np.pi * eps0 * reduced_mass * velocity**2)
        )
        atom_cm2 = 2.0 * np.pi * rutherford_length**2 * logarithm * 1.0e4
        sigma_tr += element.weight * avogadro / element.a * atom_cm2

    sigma_ct = np.zeros_like(energy)
    if sigma_table_root is not None:
        table = np.loadtxt(sigma_table_root / material / "cross_total.txt")
        source_e = 1.0 + (np.arange(table.size) + 0.5) * 259.0 / table.size
        sigma_ct = np.interp(energy, source_e, table, left=table[0], right=table[-1])
        sigma_ct = np.maximum(sigma_ct, 0.0)
    return density, stopping, straggling, sigma_tr, sigma_ct


def metric_geometry(grid: Grid) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    uu, vv = np.meshgrid(grid.u, grid.v)
    q = 1.0 + uu * uu + vv * vv
    return uu, vv, q, q ** -2


def projected_metric(u: float, v: float) -> np.ndarray:
    """Return the symmetric positive-definite projected angular metric G."""
    q = 1.0 + u * u + v * v
    return np.array(
        ((1.0 + u * u, u * v), (u * v, 1.0 + v * v)), dtype=float
    ) / np.sqrt(q)


def q1_element_stiffness(
    u_left: float,
    v_lower: float,
    du: float,
    dv: float,
) -> np.ndarray:
    """Equation (71) on one rectangular element using 2x2 Gauss quadrature."""
    gauss = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    # Local order: lower-left, lower-right, upper-left, upper-right.
    signs = ((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0))
    element = np.zeros((4, 4), dtype=float)
    det_jacobian = 0.25 * du * dv

    for xi in gauss:
        for eta in gauss:
            u = u_left + 0.5 * (xi + 1.0) * du
            v = v_lower + 0.5 * (eta + 1.0) * dv
            gradients = np.empty((4, 2), dtype=float)
            for local, (sx, sy) in enumerate(signs):
                gradients[local, 0] = sx * (1.0 + sy * eta) / (2.0 * du)
                gradients[local, 1] = sy * (1.0 + sx * xi) / (2.0 * dv)
            element += det_jacobian * (
                gradients @ projected_metric(u, v) @ gradients.T
            )
    return element


def metric_stiffness_matrix(grid: Grid) -> np.ndarray:
    """Assemble K_G after eliminating homogeneous Dirichlet boundary nodes."""
    nangle = grid.nu * grid.nv
    stiffness = np.zeros((nangle, nangle), dtype=float)
    u_min = -0.5 * grid.lu
    v_min = -0.5 * grid.lv

    for cell_j in range(grid.nv + 1):
        for cell_i in range(grid.nu + 1):
            element = q1_element_stiffness(
                u_min + cell_i * grid.du,
                v_min + cell_j * grid.dv,
                grid.du,
                grid.dv,
            )
            nodes = (
                (cell_i, cell_j),
                (cell_i + 1, cell_j),
                (cell_i, cell_j + 1),
                (cell_i + 1, cell_j + 1),
            )
            for local_a, (node_i, node_j) in enumerate(nodes):
                if not (1 <= node_i <= grid.nu and 1 <= node_j <= grid.nv):
                    continue
                row = (node_j - 1) * grid.nu + node_i - 1
                for local_b, (other_i, other_j) in enumerate(nodes):
                    if not (1 <= other_i <= grid.nu and 1 <= other_j <= grid.nv):
                        continue
                    column = (other_j - 1) * grid.nu + other_i - 1
                    stiffness[row, column] += element[local_a, local_b]

    symmetry_error = np.linalg.norm(stiffness - stiffness.T, ord=np.inf)
    symmetry_scale = max(1.0, np.linalg.norm(stiffness, ord=np.inf))
    if symmetry_error > 1.0e-12 * symmetry_scale:
        raise RuntimeError(
            f"Q1 angular stiffness is not symmetric: {symmetry_error:.3e}"
        )
    return stiffness


def metric_divergence(chi: np.ndarray, grid: Grid) -> np.ndarray:
    """Apply D_G=-M_L^-1 K_G with homogeneous chi boundary values."""
    expected = (grid.nv, grid.nu)
    if chi.shape != expected:
        raise ValueError(f"chi must have shape {expected}, got {chi.shape}")
    stiffness = metric_stiffness_matrix(grid)
    result = -(stiffness @ np.asarray(chi, dtype=float).ravel()) / (grid.du * grid.dv)
    return result.reshape(expected)


def metric_matrix(grid: Grid) -> np.ndarray:
    """Return D_G from equations (68)--(72), without posterior symmetrization."""
    matrix = -metric_stiffness_matrix(grid) / (grid.du * grid.dv)
    largest = float(np.max(np.linalg.eigvalsh(matrix)))
    if largest >= 1.0e-10:
        raise RuntimeError(f"metric angular operator is not negative definite: {largest:.3e}")
    return matrix


def energy_matrix(
    grid: Grid,
    density: float,
    stopping: np.ndarray,
    straggling: np.ndarray,
    sigma_ct: np.ndarray,
) -> np.ndarray:
    """Cell-average conservative approximation of the equation's E operator."""
    ng = grid.ng
    operator = np.zeros((ng, ng), dtype=float)
    # High-energy upwind trace for rho * d_E(S f).
    for group in range(ng):
        operator[group, group] -= density * stopping[group] / grid.de
        if group + 1 < ng:
            operator[group, group + 1] += density * stopping[group + 1] / grid.de
    # Centered diffusion of T f with homogeneous exterior values.
    scale = 0.5 * density / (grid.de * grid.de)
    for group in range(ng):
        operator[group, group] -= 2.0 * scale * straggling[group]
        if group > 0:
            operator[group, group - 1] += scale * straggling[group - 1]
        if group + 1 < ng:
            operator[group, group + 1] += scale * straggling[group + 1]
    operator -= np.diag(sigma_ct)
    return operator


def minmod3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    same = (np.sign(a) == np.sign(b)) & (np.sign(b) == np.sign(c))
    return np.where(same, np.sign(a) * np.minimum(np.abs(a), np.minimum(np.abs(b), np.abs(c))), 0.0)


def transport_rhs_line(values: np.ndarray, velocity: float, spacing: float) -> np.ndarray:
    """MUSCL finite-volume RHS for arrays shaped (..., cells)."""
    left = np.concatenate((values[..., :1], values[..., :-1]), axis=-1)
    right = np.concatenate((values[..., 1:], values[..., -1:]), axis=-1)
    slope = minmod3(1.5 * (values - left), 0.5 * (right - left), 1.5 * (right - values))
    state_left = values - 0.5 * slope
    state_right = values + 0.5 * slope
    flux = np.zeros(values.shape[:-1] + (values.shape[-1] + 1,), dtype=values.dtype)
    if velocity >= 0.0:
        flux[..., 1:-1] = velocity * state_right[..., :-1]
        flux[..., -1] = velocity * state_right[..., -1]
    else:
        flux[..., 0] = velocity * state_left[..., 0]
        flux[..., 1:-1] = velocity * state_left[..., 1:]
    return -(flux[..., 1:] - flux[..., :-1]) / spacing


class FullMetricSolver:
    def __init__(
        self,
        grid: Grid,
        material: str,
        beam_energy: float,
        sigma_e: float = 1.0,
        sigma_yz: float = 0.3,
        sigma_table_root: Path | None = None,
        secondary_fraction: float = 0.0,
    ) -> None:
        self.grid = grid
        self.material = material
        self.beam_energy = beam_energy
        self.secondary_fraction = secondary_fraction
        (
            self.density,
            self.stopping,
            self.straggling,
            self.sigma_tr,
            self.sigma_ct,
        ) = material_coefficients(material, grid.energy, sigma_table_root)
        self.energy_base = energy_matrix(
            grid, self.density, self.stopping, self.straggling, self.sigma_ct
        )
        self.uu, self.vv, self.q, self.w = metric_geometry(grid)
        self.sqrt_q = np.sqrt(self.q)
        self.angular_dg = metric_matrix(grid)
        self._energy_factors: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
        self._angle_factors: list[tuple[np.ndarray, np.ndarray]] | None = None
        self.primary = self._initial_distribution(sigma_e, sigma_yz)
        self.secondary = np.zeros_like(self.primary)

    def _initial_distribution(self, sigma_e: float, sigma_yz: float) -> np.ndarray:
        g = self.grid
        energy = np.exp(-0.5 * ((g.energy - self.beam_energy) / sigma_e) ** 2)
        yy, zz = np.meshgrid(g.y, g.z, indexing="ij")
        spatial = np.exp(-0.5 * (yy * yy + zz * zz) / (sigma_yz * sigma_yz))
        # The paper's angular sigma is much narrower than a practical reference grid.
        angular = np.zeros((g.nv, g.nu), dtype=float)
        angular[np.argmin(np.abs(g.v)), np.argmin(np.abs(g.u))] = 1.0
        state = (
            energy[:, None, None, None, None]
            * angular[None, :, :, None, None]
            * spatial[None, None, None, :, :]
        )
        weight = self.q ** -1.5
        mass = (
            np.sum(state * weight[None, :, :, None, None])
            * g.de
            * g.du
            * g.dv
            * g.dy
            * g.dz
        )
        return state / mass

    def _energy_cn(self, state: np.ndarray, step: float, source: np.ndarray | None = None) -> np.ndarray:
        result = np.empty_like(state)
        identity = np.eye(self.grid.ng)
        for j in range(self.grid.nv):
            for i in range(self.grid.nu):
                coefficient = float(self.sqrt_q[j, i])
                key = (step, coefficient)
                factors = self._energy_factors.get(key)
                if factors is None:
                    operator = coefficient * self.energy_base
                    left = identity - 0.5 * step * operator
                    right = identity + 0.5 * step * operator
                    factors = (lu_factor(left), right)
                    self._energy_factors[key] = factors
                lu, right = factors
                values = state[:, j, i].reshape(self.grid.ng, -1)
                rhs = right @ values
                if source is not None:
                    rhs += step * source[:, j, i].reshape(self.grid.ng, -1)
                result[:, j, i] = lu_solve(lu, rhs).reshape(
                    self.grid.ng, self.grid.ny, self.grid.nz
                )
        return result

    def _source(self, primary: np.ndarray) -> np.ndarray:
        """A conservative first-scatter reference kernel.

        The integral operator is fully wired, but the paper does not publish its
        tabulated sigma_cs kernel.  ``secondary_fraction`` therefore defaults to
        zero.  A nonzero value uses a documented nearest-lower-energy,
        same-angle kernel for numerical tests; it must not be called a physical
        reproduction of Figure 9.
        """
        if self.secondary_fraction <= 0.0:
            return np.zeros_like(primary)
        source = np.zeros_like(primary)
        weighted = primary * self.q[None, :, :, None, None] ** -1
        # Deposit scattered particles one energy group lower.
        source[:-1] = (
            self.secondary_fraction
            * self.sigma_ct[1:, None, None, None, None]
            * weighted[1:]
        )
        return source

    def _transport_rhs(self, state: np.ndarray) -> np.ndarray:
        rhs = np.zeros_like(state)
        for j, velocity_z in enumerate(self.grid.v):
            for i, velocity_y in enumerate(self.grid.u):
                plane = state[:, j, i]
                y_rhs = transport_rhs_line(np.moveaxis(plane, -2, -1), velocity_y, self.grid.dy)
                y_rhs = np.moveaxis(y_rhs, -1, -2)
                z_rhs = transport_rhs_line(plane, velocity_z, self.grid.dz)
                rhs[:, j, i] = y_rhs + z_rhs
        return rhs

    def _transport(self, state: np.ndarray, step: float) -> np.ndarray:
        rate = np.max(np.abs(self.grid.u)) / self.grid.dy + np.max(np.abs(self.grid.v)) / self.grid.dz
        substeps = max(1, int(np.ceil(step * rate / 0.45)))
        dt = step / substeps
        result = state
        for _ in range(substeps):
            predictor = result + dt * self._transport_rhs(result)
            result = result + 0.5 * dt * (
                self._transport_rhs(result) + self._transport_rhs(predictor)
            )
        return result

    def _prepare_angle_factors(self, step: float) -> None:
        identity_weight = np.diag(self.w.ravel())
        self._angle_factors = []
        for sigma in self.sigma_tr:
            kappa = step * self.density * sigma / 4.0
            left = identity_weight - kappa * self.angular_dg
            right = identity_weight + kappa * self.angular_dg
            self._angle_factors.append((lu_factor(left), right))

    def _angle(self, state: np.ndarray, step: float) -> np.ndarray:
        if self._angle_factors is None:
            self._prepare_angle_factors(step)
        result = np.empty_like(state)
        assert self._angle_factors is not None
        for group, (lu, right) in enumerate(self._angle_factors):
            chi = (
                state[group] * self.sqrt_q[:, :, None, None]
            ).reshape(self.grid.nu * self.grid.nv, -1)
            chi_new = lu_solve(lu, right @ chi)
            result[group] = (
                chi_new.reshape(self.grid.nv, self.grid.nu, self.grid.ny, self.grid.nz)
                / self.sqrt_q[:, :, None, None]
            )
        return result

    def _energy_half_pair(self, step: float) -> None:
        old_primary = self.primary
        new_primary = self._energy_cn(old_primary, step)
        source = 0.5 * (self._source(old_primary) + self._source(new_primary))
        self.secondary = self._energy_cn(self.secondary, step, source)
        self.primary = new_primary

    def advance(self) -> None:
        half = 0.5 * self.grid.dx
        self._energy_half_pair(half)
        self.primary = self._transport(self.primary, half)
        self.secondary = self._transport(self.secondary, half)
        self.primary = self._angle(self.primary, self.grid.dx)
        self.secondary = self._angle(self.secondary, self.grid.dx)
        self.primary = self._transport(self.primary, half)
        self.secondary = self._transport(self.secondary, half)
        self._energy_half_pair(half)

    def _energy_rhs(self, state: np.ndarray) -> np.ndarray:
        result = np.empty_like(state)
        for j in range(self.grid.nv):
            for i in range(self.grid.nu):
                values = state[:, j, i].reshape(self.grid.ng, -1)
                result[:, j, i] = (
                    self.sqrt_q[j, i] * (self.energy_base @ values)
                ).reshape(self.grid.ng, self.grid.ny, self.grid.nz)
        return result

    def score_dose_planes(self) -> tuple[np.ndarray, np.ndarray]:
        """Local primary and total dose on the transverse Cartesian grid."""
        primary_rhs = self._energy_rhs(self.primary)
        secondary_rhs = self._energy_rhs(self.secondary)
        source = self._source(self.primary)
        angular_weight = self.q ** -1.5 * self.grid.du * self.grid.dv
        energy_weight = self.grid.energy * self.grid.de

        def deposited(rhs: np.ndarray) -> np.ndarray:
            moment = np.einsum("g,gvuyz->vuyz", energy_weight, rhs, optimize=True)
            return -np.einsum("vu,vuyz->yz", angular_weight, moment, optimize=True)

        primary_power = deposited(primary_rhs)
        total_power = deposited(primary_rhs + secondary_rhs + source)
        # Remaining Emin kinetic energy crossing the lower face.
        cutoff_weight = (
            self.density
            * self.grid.emin
            * self.stopping[0]
            * self.sqrt_q
            * angular_weight
        )
        primary_cutoff = np.einsum("vu,vuyz->yz", cutoff_weight, self.primary[0], optimize=True)
        total_cutoff = primary_cutoff + np.einsum(
            "vu,vuyz->yz", cutoff_weight, self.secondary[0], optimize=True
        )
        primary_dose = (primary_power + primary_cutoff) / self.density
        total_dose = (total_power + total_cutoff) / self.density
        return primary_dose, total_dose

    def score_idd(self) -> tuple[float, float]:
        primary_dose, total_dose = self.score_dose_planes()
        area = self.grid.dy * self.grid.dz
        return float(np.sum(primary_dose) * area), float(np.sum(total_dose) * area)

    def run(self, output: Path) -> None:
        output.mkdir(parents=True, exist_ok=True)
        primary_rows = []
        total_rows = []
        for depth_index in range(self.grid.nx + 1):
            primary_idd, total_idd = self.score_idd()
            depth = depth_index * self.grid.dx
            primary_rows.append((depth, primary_idd))
            total_rows.append((depth, total_idd))
            if depth_index < self.grid.nx:
                self.advance()
        np.savetxt(
            output / "idd_output.txt",
            np.asarray(primary_rows),
            header="depth_cm primary_idd",
        )
        np.savetxt(
            output / "idd_total_output.txt",
            np.asarray(total_rows),
            header="depth_cm total_idd",
        )
        diagnostics = np.array(
            [[
                np.linalg.norm(self.angular_dg - self.angular_dg.T, ord=np.inf),
                float(np.max(np.linalg.eigvalsh(self.angular_dg))),
                float(np.min(np.linalg.eigvalsh(np.diag(self.w.ravel()) - self.angular_dg))),
            ]]
        )
        np.savetxt(
            output / "angular_operator_diagnostics.txt",
            diagnostics,
            header="symmetry_inf_norm max_eigenvalue_DG min_eigenvalue_W_minus_DG",
        )


def plot_idd(output: Path, material: str, energy: float) -> None:
    primary = np.loadtxt(output / "idd_output.txt", comments="#")
    total = np.loadtxt(output / "idd_total_output.txt", comments="#")

    def normalized(values: np.ndarray) -> np.ndarray:
        peak = float(np.max(values))
        return values / peak if peak > 0.0 else values

    fig, axis = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    axis.plot(primary[:, 0], normalized(primary[:, 1]), label="primary")
    axis.plot(total[:, 0], normalized(total[:, 1]), label="primary + secondary")
    axis.set(
        xlabel="Depth x (cm)",
        ylabel="Normalized IDD",
        title=f"Full projected metric | {material} {energy:g} MeV",
    )
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output / "idd_full_metric.png", dpi=200)
    fig.savefig(output / "idd_full_metric.pdf")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=sorted(MATERIALS), default="water")
    parser.add_argument("--energy", type=float, default=100.0)
    parser.add_argument("--nx", type=int, default=120)
    parser.add_argument("--ng", type=int, default=48)
    parser.add_argument("--ny", type=int, default=5)
    parser.add_argument("--nz", type=int, default=5)
    parser.add_argument("--nu", type=int, default=9)
    parser.add_argument("--nv", type=int, default=9)
    parser.add_argument("--lx", type=float, default=10.0)
    parser.add_argument("--secondary-fraction", type=float, default=0.0)
    parser.add_argument(
        "--sigma-table-root",
        type=Path,
        default=Path("/home/xj/BFPn_GPU_Solver/BFPn_CPU_Solver"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "full_metric_smoke",
    )
    args = parser.parse_args()
    if args.secondary_fraction < 0.0:
        parser.error("--secondary-fraction must be nonnegative")
    emax = max(110.0, args.energy + 10.0)
    grid = Grid(
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        ng=args.ng,
        nu=args.nu,
        nv=args.nv,
        lx=args.lx,
        emax=emax,
    )
    solver = FullMetricSolver(
        grid,
        args.material,
        args.energy,
        sigma_table_root=args.sigma_table_root,
        secondary_fraction=args.secondary_fraction,
    )
    solver.run(args.output)
    plot_idd(args.output, args.material, args.energy)
    print(args.output / "idd_full_metric.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
