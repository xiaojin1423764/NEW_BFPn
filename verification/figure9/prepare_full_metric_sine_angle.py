"""Weighted sine Galerkin discretization of the ORIGINAL full angular operator.

chi=sqrt(q)*psi, M_ab=int(phi_a phi_b/q^2),
K_ab=int(grad(phi_a)^T G grad(phi_b)).
M dc/dx=-(rho*sigma_tr/2) K c; exponentiate this finite-dimensional system.
No q=1 substitution, constant-metric replacement, or diagonal mode truncation.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, expm

from prepare_sine_galerkin_angle import assemble, bone_sigma_tr, sine_basis

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'eq112_113_weak_reference_secondary/full_metric_sine_bone230'


def strong_form_check(n, mass, stiffness):
    """Independently integrate the expanded divergence, including both mixed terms."""
    z, weights = leggauss(96)
    b, db = sine_basis(z, n)
    phi = np.einsum('ui,vj->uvij', b, b).reshape(len(z)**2, n*n)
    phi_u = np.einsum('ui,vj->uvij', db, b).reshape(len(z)**2, n*n)
    phi_v = np.einsum('ui,vj->uvij', b, db).reshape(len(z)**2, n*n)
    phi_uv = np.einsum('ui,vj->uvij', db, db).reshape(len(z)**2, n*n)
    u, v = np.meshgrid(z, z, indexing='ij')
    u, v = u.ravel(), v.ravel()
    q = 1 + u*u + v*v
    w = np.outer(weights, weights).ravel()
    mode_u, mode_v = np.meshgrid(np.arange(1, n+1), np.arange(1, n+1), indexing='ij')
    phi_uu = -phi * (np.pi * mode_u.ravel() / 2)**2
    phi_vv = -phi * (np.pi * mode_v.ravel() / 2)**2
    # div(G grad chi), with div(G)'s first/second columns = 2u/sqrt(q), 2v/sqrt(q).
    strong = ((1+u*u)[:, None]*phi_uu + 2*(u*v)[:, None]*phi_uv +
              (1+v*v)[:, None]*phi_vv + 2*u[:, None]*phi_u +
              2*v[:, None]*phi_v) / np.sqrt(q)[:, None]
    by_parts = -phi.T @ (w[:, None] * strong)
    relative = float(np.linalg.norm(by_parts - stiffness) / np.linalg.norm(stiffness))
    assert relative < 2e-12, relative
    # The complete q^{-2} weighted mass must differ from the constant-metric mass.
    small_mass = phi.T @ (w[:, None] * phi)
    assert np.linalg.norm(mass - small_mass) > .1
    # Isolate the mixed G12 contribution: it must be present and nonzero.
    mixed = phi_u.T @ ((w*u*v/np.sqrt(q))[:, None]*phi_v)
    mixed += mixed.T
    assert np.linalg.norm(mixed) / np.linalg.norm(stiffness) > .01
    return {'strong_vs_weak_relative_error': relative,
            'mixed_stiffness_relative_norm': float(np.linalg.norm(mixed) / np.linalg.norm(stiffness))}


def build(case='bone230', output_base=None, n=11):
    from prepare_water_dst_angle import water_sigma_tr
    material = 'water' if case.startswith('water') else 'bone'
    energy = int(case[-3:])
    ng = 500
    dt = .005 if energy == 100 else .02
    density = 1. if material == 'water' else 1.757
    output_base = Path(output_base) if output_base is not None else BASE
    output = output_base / f'operators/{case}_n{n}_full_metric.bin'
    if output.exists():
        raise RuntimeError(f'Refusing to overwrite {output}')
    mass, stiffness, nodal, inverse = assemble(n, nq=96)
    mass_low, stiffness_low, _, _ = assemble(n, nq=64)
    mass_error = float(np.linalg.norm(mass - mass_low) / np.linalg.norm(mass))
    stiffness_error = float(np.linalg.norm(stiffness - stiffness_low) / np.linalg.norm(stiffness))
    assert mass_error < 2e-12 and stiffness_error < 2e-12
    validation = strong_form_check(n, mass, stiffness)
    eig, vectors = eigh(stiffness, mass)
    assert eig.min() > 0
    np.testing.assert_allclose(vectors.T @ mass @ vectors, np.eye(n*n), atol=3e-13)
    eigen_residual = float(np.linalg.norm(stiffness @ vectors - (mass @ vectors)*eig) /
                           np.linalg.norm(stiffness @ vectors))
    assert eigen_residual < 2e-12
    grid = -1 + (np.arange(n)+1) * 2/(n+1)
    u, v = np.meshgrid(grid, grid, indexing='ij')
    sqrt_q = np.sqrt(1 + u.ravel()**2 + v.ravel()**2)
    # psi nodes -> chi nodes -> sine coefficients -> generalized eigenvectors,
    # then back to chi nodes and finally psi nodes. No weighted factor is dropped.
    left = (nodal @ vectors) / sqrt_q[:, None]
    right = (vectors.T @ mass @ inverse) * sqrt_q[None, :]
    np.testing.assert_allclose(left @ right, np.eye(n*n), atol=3e-13)
    matrix = np.empty((ng, n*n, n*n))
    sigma_function = water_sigma_tr if material == 'water' else bone_sigma_tr
    sigma = np.array([sigma_function(1 + (g+.5)*259/ng) for g in range(ng)])
    direct_error = 0.
    for g in range(ng):
        tau = dt*density*sigma[g]/2
        propagator = (left * np.exp(-tau*eig)) @ right
        matrix[g] = propagator.T  # file format is [input, output]
        if g in (0, 191, 442, 499):
            direct = nodal @ expm(-tau*np.linalg.solve(mass, stiffness)) @ inverse
            direct = direct * sqrt_q[None, :] / sqrt_q[:, None]
            error = float(np.max(np.abs(propagator - direct)))
            direct_error = max(direct_error, error)
            np.testing.assert_allclose(propagator, direct, rtol=3e-11, atol=3e-12)
    # A manufactured generalized eigenmode has its known exact exponential decay.
    probe = left[:, 7] + .3*left[:, 23]
    expected = left[:, 7]*np.exp(-dt*density*sigma[442]*eig[7]/2)
    expected += .3*left[:, 23]*np.exp(-dt*density*sigma[442]*eig[23]/2)
    np.testing.assert_allclose(matrix[442].T @ probe, expected, atol=3e-13)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as stream:
        stream.write(struct.pack('<ii', n, ng))
        matrix.tofile(stream)
        # Retain the shared loader's legacy trailing field; no special beam reset.
        np.zeros((ng, n*n)).tofile(stream)
    np.savez(output_base / f'operators/{case}_galerkin_matrices.npz', mass=mass, stiffness=stiffness,
             nodal=nodal, inverse=inverse, eigenvalues=eig, eigenvectors=vectors,
             sqrt_q=sqrt_q, sigma_tr=sigma)
    info = {
        'method': 'Full-metric weighted sine Galerkin for chi=sqrt(q)*psi, exact semidiscrete exponential',
        'small_angle_approximation': False,
        'mass': 'integral phi_a*phi_b/q^2',
        'stiffness': 'integral grad(phi_a)^T G grad(phi_b), full variable G including both G12 terms',
        'state_mapping': 'psi -> sqrt(q)*psi -> sine coefficients -> generalized eigenbasis -> exp -> psi',
        'boundary': 'homogeneous Dirichlet on [-1,1]^2',
        'case': case, 'material': material,
        'n': n, 'ng': ng, 'dt_cm': dt, 'density_g_per_cm3': density,
        'energy_min_MeV': 1., 'energy_length_MeV': 259., 'quadrature_per_axis': 96,
        'validation': {**validation, 'mass_64_vs_96_relative_error': mass_error,
                       'stiffness_64_vs_96_relative_error': stiffness_error,
                       'generalized_eigen_relative_residual': eigen_residual,
                       'direct_expm_max_absolute_error': direct_error,
                       'manufactured_eigenmode': 'passed', 'zero_step_identity': 'passed'},
        'matrix_storage': 'input-major, output-minor; maps psi directly',
        'limitations': f'Finite {n}x{n} sine basis and nodal interpolation between split steps; no claim of exact continuum solution or positivity.'}
    output.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps({'output': str(output), **info}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('water100', 'water230', 'bone100', 'bone230'), default='bone230')
    parser.add_argument('--angle', type=int, choices=(11, 21), default=11)
    parser.add_argument('--output-base', type=Path)
    args = parser.parse_args()
    build(args.case, args.output_base, args.angle)
