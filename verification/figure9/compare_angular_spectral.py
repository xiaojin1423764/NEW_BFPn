"""Spectral diagonalization of the existing Figure 9 angular discretization.

This is an isolated diagnostic with the same unit discrete delta, Q1 stiffness,
diagonal angular weight and Dirichlet boundary as the CUDA angle step.
"""

import json

import numpy as np
from scipy.linalg import eigh
from scipy import sparse
from scipy.sparse.linalg import expm_multiply, splu

from diagnose_delta_angle_diffusion import angular_geometry, water_sigma_tr


def compare(n: int, energy_mev: float, depth_cm: float):
    h, weight, generator, delta = angular_geometry(n)
    # D is symmetric and W is positive. Diagonalize W^(-1/2) D W^(-1/2).
    sqrt_w = np.sqrt(weight)
    symmetric = (sqrt_w[:, None] * generator.toarray()) / sqrt_w[None, :]
    symmetry_error = float(np.max(np.abs(symmetric - symmetric.T)))
    assert symmetry_error < 1e-10
    eigenvalues, vectors = eigh(symmetric, check_finite=True)
    assert eigenvalues[-1] < 0
    coefficients = vectors.T @ (sqrt_w * delta)
    tau = 0.5 * water_sigma_tr(energy_mev) * depth_cm
    steps = round(depth_cm / 0.02)
    step_tau = tau / steps

    spectral_exact = vectors @ (np.exp(tau * eigenvalues) * coefficients) / sqrt_w
    sparse_exact = expm_multiply(tau * generator, delta)
    spectral_cn = vectors @ (
        ((1 + 0.5 * step_tau * eigenvalues) /
         (1 - 0.5 * step_tau * eigenvalues)) ** steps
        * coefficients
    ) / sqrt_w
    identity = sparse.eye(n * n, format='csc')
    left = splu(identity - 0.5 * step_tau * generator)
    right = identity + 0.5 * step_tau * generator
    direct_cn = delta.copy()
    for _ in range(steps):
        direct_cn = left.solve(right @ direct_cn)

    norm = lambda x: h * h * np.dot(weight, np.abs(x))
    coord = -1 + (np.arange(n) + 1) * h
    u, v = np.meshgrid(coord, coord)
    r2 = (u * u + v * v).ravel()
    moment = lambda x: h * h * np.dot(weight * r2, x)
    return {
        'grid': n,
        'energy_MeV': energy_mev,
        'depth_cm': depth_cm,
        'steps': steps,
        'spectral_vs_sparse_exponential_relative_L1':
            float(norm(spectral_exact - sparse_exact) / norm(sparse_exact)),
        'spectral_CN_vs_direct_CN_relative_L1':
            float(norm(spectral_cn - direct_cn) / norm(direct_cn)),
        'CN_vs_exact_relative_L1':
            float(norm(direct_cn - spectral_exact) / norm(spectral_exact)),
        'spectral_exact_center': float(spectral_exact[n*n//2]),
        'spectral_exact_second_moment': float(moment(spectral_exact)),
        'CN_second_moment': float(moment(direct_cn)),
        'spectral_exact_mass': float(h*h*np.dot(weight, spectral_exact)),
        'eigenvalue_min': float(eigenvalues[0]),
        'eigenvalue_max': float(eigenvalues[-1]),
        'symmetry_error': symmetry_error,
    }


if __name__ == '__main__':
    for energy, depth in ((230.0, 0.02), (230.0, 10.0), (10.0, 0.02), (1.25, 0.02)):
        for grid in (11, 21):
            print(json.dumps(compare(grid, energy, depth), sort_keys=True), flush=True)
