"""Isolated angular diffusion diagnostic using the figure 9 Q1/CN discretization.

The incident distribution is a unit discrete delta at u=v=0.  This script
does not run or modify the full transport solver or its fixed baseline.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply, splu


def water_sigma_tr(energy_mev: float) -> float:
    """Exact constants and water mixture from bfpm_solver.cu."""
    proton_mass = 1.673e-27
    electron_mass = 9.10956e-31
    speed_of_light = 2.998e8
    fine_structure = 1.0 / 137.0
    charge = 1.6e-19
    permittivity = 8.8541878128e-12
    avogadro = 6.02214076e23
    beta2 = energy_mev * (energy_mev + 2.0 * 938.3) / (energy_mev + 938.3) ** 2
    gamma = 1.0 / math.sqrt(1.0 - beta2)
    velocity = speed_of_light * math.sqrt(beta2)
    momentum = gamma * proton_mass * velocity
    total = 0.0
    for atomic_number, mass_number, fraction in ((1, 1.0, 0.1111), (8, 16.0, 0.8889)):
        reduced_mass = proton_mass * mass_number / (1.0 + mass_number)
        screening = atomic_number ** (2.0 / 3.0) * (
            fine_structure * electron_mass * speed_of_light / momentum
        ) ** 2
        logarithm = math.log((screening + 1.0) / screening) - 1.0 / (screening + 1.0)
        rutherford_length = (
            atomic_number * charge**2
            / (4.0 * math.pi * permittivity * reduced_mass * velocity**2)
        )
        sigma_atom_cm2 = 2.0 * math.pi * rutherford_length**2 * logarithm * 1.0e4
        total += fraction * avogadro / mass_number * sigma_atom_cm2
    return total


def angular_geometry(n: int, length: float = 2.0):
    """Port assembleFullMetricAngularGeometry from angle_diffusion.cu."""
    h = length / (n + 1)
    size = n * n
    coordinates = -0.5 * (n + 1) * h + (np.arange(n) + 1) * h
    u, v = np.meshgrid(coordinates, coordinates)
    q = 1.0 + u.ravel() ** 2 + v.ravel() ** 2
    weight = 1.0 / q**2
    gauss = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    local_i = (0, 1, 0, 1)
    local_j = (0, 0, 1, 1)
    rows, columns, values = [], [], []
    for cell_j in range(n + 1):
        for cell_i in range(n + 1):
            element = np.zeros((4, 4))
            for xi in gauss:
                grad_v = np.array((
                    -(1.0 - xi), -(1.0 + xi), 1.0 - xi, 1.0 + xi
                )) / (2.0 * h)
                for eta in gauss:
                    grad_u = np.array((
                        -(1.0 - eta), 1.0 - eta, -(1.0 + eta), 1.0 + eta
                    )) / (2.0 * h)
                    uu = -0.5 * length + (cell_i + 0.5 * (xi + 1.0)) * h
                    vv = -0.5 * length + (cell_j + 0.5 * (eta + 1.0)) * h
                    qq = 1.0 + uu * uu + vv * vv
                    inv_sqrt_q = 1.0 / math.sqrt(qq)
                    g11 = (1.0 + uu * uu) * inv_sqrt_q
                    g12 = uu * vv * inv_sqrt_q
                    g22 = (1.0 + vv * vv) * inv_sqrt_q
                    element += 0.25 * h * h * (
                        g11 * np.outer(grad_u, grad_u)
                        + g12 * np.outer(grad_u, grad_v)
                        + g12 * np.outer(grad_v, grad_u)
                        + g22 * np.outer(grad_v, grad_v)
                    )
            for a in range(4):
                node_i = cell_i + local_i[a]
                node_j = cell_j + local_j[a]
                if not (1 <= node_i <= n and 1 <= node_j <= n):
                    continue
                row = (node_j - 1) * n + node_i - 1
                for b in range(4):
                    other_i = cell_i + local_i[b]
                    other_j = cell_j + local_j[b]
                    if 1 <= other_i <= n and 1 <= other_j <= n:
                        rows.append(row)
                        columns.append((other_j - 1) * n + other_i - 1)
                        values.append(-element[a, b] / h**2)
    d_g = sparse.coo_matrix((values, (rows, columns)), shape=(size, size)).tocsr()
    assert np.max(np.abs((d_g - d_g.T).data), initial=0.0) < 1e-10
    generator = sparse.diags(1.0 / weight) @ d_g
    initial = np.zeros(size)
    initial[size // 2] = 1.0 / (h * h * weight[size // 2])
    return h, weight, generator.tocsc(), initial


def summarize(n: int, energy_mev: float, dt_cm: float = 0.02):
    h, weight, generator, initial = angular_geometry(n)
    sigma = water_sigma_tr(energy_mev)
    tau = 0.5 * sigma * dt_cm  # density = 1 g/cm^3 for water
    identity = sparse.eye(n * n, format="csc")
    cn = splu(identity - 0.5 * tau * generator).solve(
        initial + 0.5 * tau * generator @ initial
    )
    half_be = splu(identity - 0.5 * tau * generator)
    rannacher = half_be.solve(half_be.solve(initial))
    reference = expm_multiply(tau * generator, initial)
    mass = lambda state: h * h * np.dot(weight, state)
    norm = lambda state: h * h * np.dot(weight, np.abs(state))
    center = n * n // 2
    return {
        "grid": n,
        "energy_MeV": energy_mev,
        "sigma_tr_cm2_per_g": sigma,
        "tau_over_h2": tau / h**2,
        "initial_center": initial[center],
        "reference_center": reference[center],
        "cn_center": cn[center],
        "rannacher_center": rannacher[center],
        "cn_relative_L1_error": norm(cn - reference) / norm(reference),
        "rannacher_relative_L1_error": norm(rannacher - reference) / norm(reference),
        "cn_vs_rannacher_relative_L1": norm(cn - rannacher) / norm(reference),
        "cn_mass": mass(cn),
        "rannacher_mass": mass(rannacher),
        "cn_min": cn.min(),
        "rannacher_min": rannacher.min(),
    }


def spatial_resolution_scan(depth_cm: float = 10.0, energy_mev: float = 230.0):
    """Exact time evolution of the *discrete* operator for a fixed energy.

    The fixed energy is a diagnostic coefficient, not a proton energy history.
    """
    sigma = water_sigma_tr(energy_mev)
    rows = []
    for n in (11, 21, 41, 81, 161, 321):
        h, weight, generator, initial = angular_geometry(n)
        exact = expm_multiply(0.5 * sigma * depth_cm * generator, initial)
        row = {
            "grid": n,
            "depth_cm": depth_cm,
            "fixed_energy_MeV": energy_mev,
            "h": h,
            "exact_time_center": exact[n * n // 2],
            "exact_time_mass": h * h * np.dot(weight, exact),
        }
        if n in (11, 21):
            dt = 0.02
            steps = round(depth_cm / dt)
            tau = 0.5 * sigma * dt
            identity = sparse.eye(n * n, format="csc")
            left = splu(identity - 0.5 * tau * generator)
            right = identity + 0.5 * tau * generator
            cn = initial.copy()
            for _ in range(steps):
                cn = left.solve(right @ cn)
            row["cn_center"] = cn[n * n // 2]
            row["cn_relative_L1_error"] = (
                h * h * np.dot(weight, np.abs(cn - exact))
                / (h * h * np.dot(weight, np.abs(exact)))
            )
            half_be = splu(identity - 0.5 * tau * generator)
            rannacher = half_be.solve(half_be.solve(initial))
            for _ in range(1, steps):
                rannacher = left.solve(right @ rannacher)
            row["rannacher_center"] = rannacher[n * n // 2]
            row["rannacher_relative_L1_error"] = (
                h * h * np.dot(weight, np.abs(rannacher - exact))
                / (h * h * np.dot(weight, np.abs(exact)))
            )
        rows.append(row)
    return rows


if __name__ == "__main__":
    import json

    for energy in (230.0, 100.0, 10.0, 1.25):
        for grid in (11, 21):
            print(json.dumps(summarize(grid, energy), sort_keys=True))
    for result in spatial_resolution_scan():
        print(json.dumps(result, sort_keys=True))
