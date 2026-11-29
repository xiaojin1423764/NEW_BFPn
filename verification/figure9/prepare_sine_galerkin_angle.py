"""Assemble a sine Galerkin angular step for uniform 11/21 node grids.

The sine basis satisfies the same zero boundary on [-1,1]^2 and has an
orthogonal transform on the solver's uniformly spaced interior nodes.
"""

import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parent
COMPOSITION = (
    (1, 1.0, 0.042), (6, 12.0, 0.194), (7, 14.0, 0.040),
    (8, 16.0, 0.425), (11, 23.0, 0.001), (12, 24.0, 0.002),
    (15, 31.0, 0.092), (16, 32.0, 0.003), (20, 40.0, 0.201),
)


def bone_sigma_tr(energy_mev):
    mp, me, light, charge = 1.673e-27, 9.10956e-31, 2.998e8, 1.6e-19
    alpha, eps0, avogadro = 1/137, 8.8541878128e-12, 6.02214076e23
    beta2 = energy_mev*(energy_mev+2*938.3)/(energy_mev+938.3)**2
    gamma = 1/np.sqrt(1-beta2)
    velocity = light*np.sqrt(beta2)
    momentum = gamma*mp*velocity
    mixture = 0.0
    for z, mass, fraction in COMPOSITION:
        reduced = mp*mass/(1+mass)
        screening = z**(2/3)*(alpha*me*light/momentum)**2
        logarithm = np.log((1+screening)/screening)-1/(1+screening)
        length = z*charge**2/(4*np.pi*eps0*reduced*velocity**2)
        mixture += fraction*avogadro/mass*2*np.pi*length**2*logarithm*1e4
    return mixture


def sine_basis(points, n):
    modes = np.arange(1, n+1)
    phase = np.pi/2*np.outer(points+1, modes)
    basis = np.sin(phase)
    derivative = (np.pi/2*modes)*np.cos(phase)
    return basis, derivative


def assemble(n, nq=None):
    nq = nq or max(3*n+8, 48)
    z, w = leggauss(nq)
    b, db = sine_basis(z, n)
    phi = np.einsum('ui,vj->uvij', b, b).reshape(nq*nq, n*n)
    phi_u = np.einsum('ui,vj->uvij', db, b).reshape(nq*nq, n*n)
    phi_v = np.einsum('ui,vj->uvij', b, db).reshape(nq*nq, n*n)
    u, v = np.meshgrid(z, z, indexing='ij')
    u, v = u.ravel(), v.ravel()
    quadrature = np.outer(w, w).ravel()
    q = 1+u*u+v*v
    invsqrt = 1/np.sqrt(q)
    mass = phi.T @ ((quadrature/q**2)[:, None]*phi)
    stiffness = phi_u.T @ ((quadrature*(1+u*u)*invsqrt)[:, None]*phi_u)
    stiffness += phi_u.T @ ((quadrature*u*v*invsqrt)[:, None]*phi_v)
    stiffness += phi_v.T @ ((quadrature*u*v*invsqrt)[:, None]*phi_u)
    stiffness += phi_v.T @ ((quadrature*(1+v*v)*invsqrt)[:, None]*phi_v)
    mass = (mass+mass.T)/2
    stiffness = (stiffness+stiffness.T)/2
    h = 2/(n+1)
    grid = -1+(np.arange(n)+1)*h
    bg, _ = sine_basis(grid, n)
    nodal = np.kron(bg, bg)
    # DST-I orthogonality: B^{-1} = h^2 B^T.
    inverse = h*h*nodal.T
    assert np.max(np.abs(nodal@inverse-np.eye(n*n))) < 1e-12
    return mass, stiffness, nodal, inverse


def operators(n, ng=500, energy_min=1.0, length_e=259.0,
              dt=0.02, density=1.757):
    started = time.monotonic()
    mass, stiffness, nodal, inverse = assemble(n)
    eig, vectors = eigh(stiffness, mass)
    left = nodal@vectors
    right = vectors.T@mass@inverse
    center_basis, _ = sine_basis(np.array([0.0]), n)
    delta_rhs = np.outer(center_basis[0], center_basis[0]).ravel()
    delta_modes = vectors.T@delta_rhs
    h = 2/(n+1)
    matrix = np.empty((ng,n*n,n*n), dtype=np.float64)
    delta = np.empty((ng,n*n), dtype=np.float64)
    for g in range(ng):
        energy = energy_min+(g+0.5)*length_e/ng
        tau = 0.5*dt*density*bone_sigma_tr(energy)
        decay = np.exp(-tau*eig)
        # Column-major image of the nodal propagator: neighboring CUDA
        # threads load neighboring output rows for each input column.
        matrix[g] = ((left*decay)@right).T
        delta[g] = left@(decay*delta_modes)
    info = {
        'basis': 'tensor sine Galerkin on [-1,1]^2',
        'n': n, 'ng': ng, 'energy_min': energy_min, 'length_e': length_e,
        'dt_cm': dt, 'density_g_per_cm3': density,
        'nodal_transform_condition': float(np.linalg.cond(nodal)),
        'eigenvalue_min': float(eig[0]), 'eigenvalue_max': float(eig[-1]),
        'first_step_delta_center_230': float(delta[min(ng-1,int((230-energy_min)/(length_e/ng))),n*n//2]),
        'first_step_delta_min_230': float(delta[min(ng-1,int((230-energy_min)/(length_e/ng)))].min()),
        'matrix_storage': 'input-major, output-minor',
        'seconds': time.monotonic()-started,
    }
    return matrix, delta, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angle', type=int, choices=(11,21), required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    matrix, delta, info = operators(args.angle)
    out = args.output or Path('/tmp/new-bfpn-sine-galerkin-angle')/f'bone230_n{args.angle}.bin'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('wb') as f:
        f.write(struct.pack('<ii', args.angle, 500))
        matrix.tofile(f)
        delta.tofile(f)
    (out.with_suffix('.json')).write_text(json.dumps(info, indent=2))
    print(json.dumps({'output':str(out),**info}), flush=True)


if __name__ == '__main__':
    main()
