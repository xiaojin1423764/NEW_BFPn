"""Independent Chebyshev Galerkin angular diffusion with a unit delta beam.

This uses the same full metric, angular domain, zero boundary, and water
transport cross section as the Figure 9 Q1 solver. It changes only the angular
space discretization and evolves its semidiscrete system exactly in time.
"""

import argparse
import json
import time

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebval
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh
from scipy.sparse.linalg import expm_multiply

from diagnose_delta_angle_diffusion import angular_geometry, water_sigma_tr


def chebyshev_basis(points, order):
    basis = np.empty((len(points), order))
    derivative = np.empty_like(basis)
    for k in range(order):
        coefficients = np.zeros(k + 1)
        coefficients[k] = 1.0
        value = chebval(points, coefficients)
        slope = chebval(points, chebder(coefficients)) if k else np.zeros_like(points)
        basis[:, k] = (1 - points**2) * value
        derivative[:, k] = -2 * points * value + (1 - points**2) * slope
    return basis, derivative


def spectral_solution(order, tau, quadrature_count=None):
    started = time.monotonic()
    nq = quadrature_count or max(2 * order + 8, 48)
    nodes, weights = leggauss(nq)
    b, db = chebyshev_basis(nodes, order)
    phi = np.einsum('ui,vj->uvij', b, b).reshape(nq*nq, order*order)
    phi_u = np.einsum('ui,vj->uvij', db, b).reshape(nq*nq, order*order)
    phi_v = np.einsum('ui,vj->uvij', b, db).reshape(nq*nq, order*order)
    u, v = np.meshgrid(nodes, nodes, indexing='ij')
    u, v = u.ravel(), v.ravel()
    q = 1 + u*u + v*v
    quadrature = np.outer(weights, weights).ravel()
    mass_weight = quadrature / q**2
    inv_sqrt_q = 1 / np.sqrt(q)
    g11 = (1 + u*u) * inv_sqrt_q
    g12 = u*v * inv_sqrt_q
    g22 = (1 + v*v) * inv_sqrt_q

    mass = phi.T @ (mass_weight[:, None] * phi)
    stiffness = phi_u.T @ ((quadrature*g11)[:, None] * phi_u)
    stiffness += phi_u.T @ ((quadrature*g12)[:, None] * phi_v)
    stiffness += phi_v.T @ ((quadrature*g12)[:, None] * phi_u)
    stiffness += phi_v.T @ ((quadrature*g22)[:, None] * phi_v)
    mass = (mass + mass.T) / 2
    stiffness = (stiffness + stiffness.T) / 2
    assembled_seconds = time.monotonic() - started

    # The delta is represented by the weak functional phi -> phi(0, 0).
    center_basis, _ = chebyshev_basis(np.array([0.0]), order)
    source = np.outer(center_basis[0], center_basis[0]).ravel()
    eigenvalues, modes = eigh(stiffness, mass, check_finite=True)
    state_coefficients = modes @ (np.exp(-tau * eigenvalues) * (modes.T @ source))
    field = phi @ state_coefficients
    total_mass = float(mass_weight @ field)
    moment2 = float((mass_weight*(u*u+v*v)) @ field)
    center = float(source @ state_coefficients)
    negative_mass = float(mass_weight @ np.maximum(-field, 0))
    elapsed = time.monotonic() - started
    return {
        'method': 'Chebyshev Galerkin', 'order_per_axis': order,
        'degrees_of_freedom': order*order, 'quadrature_per_axis': nq,
        'mass': total_mass, 'second_moment': moment2,
        'center_density': center, 'negative_mass_at_quadrature': negative_mass,
        'min_density_at_quadrature': float(field.min()),
        'smallest_eigenvalue': float(eigenvalues[0]),
        'assembled_seconds': assembled_seconds, 'total_seconds': elapsed,
    }


def q1_solution(n, tau):
    started = time.monotonic()
    h, weight, generator, delta = angular_geometry(n)
    field = expm_multiply(tau*generator, delta)
    coordinates = -1 + (np.arange(n) + 1)*h
    u, v = np.meshgrid(coordinates, coordinates)
    w = h*h*weight
    return {
        'method': 'Q1 mass lumped', 'grid': n, 'degrees_of_freedom': n*n,
        'mass': float(w @ field),
        'second_moment': float((w*(u*u+v*v).ravel()) @ field),
        'center_density': float(field[n*n//2]),
        'negative_mass_at_nodes': float(w @ np.maximum(-field, 0)),
        'min_density_at_nodes': float(field.min()),
        'total_seconds': time.monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--energy', type=float, default=230.0)
    parser.add_argument('--depth', type=float, default=10.0)
    parser.add_argument('--orders', type=int, nargs='+', default=[6, 10, 14, 20, 28])
    parser.add_argument('--q1-grids', type=int, nargs='+', default=[11, 21, 41, 81, 161, 321])
    args = parser.parse_args()
    tau = 0.5 * water_sigma_tr(args.energy) * args.depth
    print(json.dumps({'energy_MeV': args.energy, 'depth_cm': args.depth,
                      'tau': tau, 'angular_rms_per_axis_approx': np.sqrt(2*tau)}), flush=True)
    for order in args.orders:
        print(json.dumps(spectral_solution(order, tau), sort_keys=True), flush=True)
    for grid in args.q1_grids:
        print(json.dumps(q1_solution(grid, tau), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
