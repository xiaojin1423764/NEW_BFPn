"""Prepare the water centered-FD/DST-I CN operator at 11x11 nodes."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'eq112_113_weak_reference_secondary/centered_fd_water'


def water_sigma_tr(energy):
    mp, me, light, charge = 1.673e-27, 9.10956e-31, 2.998e8, 1.6e-19
    alpha, eps0, avogadro = 1 / 137, 8.8541878128e-12, 6.02214076e23
    beta2 = energy * (energy + 2 * 938.3) / (energy + 938.3)**2
    velocity = light * np.sqrt(beta2)
    momentum = mp * velocity / np.sqrt(1 - beta2)
    mixture = 0.
    for z, mass, fraction in ((1, 1., .1111), (8, 16., .8889)):
        reduced = mp * mass / (1 + mass)
        screening = z**(2 / 3) * (alpha * me * light / momentum)**2
        logarithm = np.log((1 + screening) / screening) - 1 / (1 + screening)
        length = z * charge**2 / (4 * np.pi * eps0 * reduced * velocity**2)
        mixture += fraction * avogadro / mass * 2 * np.pi * length**2 * logarithm * 1e4
    return mixture


def build(energy):
    n, ng = 11, 500
    dt = (10 if energy == 100 else 40) / 2000
    output = BASE / f'operators/water{energy}_n11.bin'
    if output.exists():
        raise RuntimeError(f'Refusing to overwrite {output}')
    h = 2 / (n + 1)
    index = np.arange(1, n + 1)
    sine = np.sin(np.pi * np.outer(index, index) / (n + 1))
    transform = np.kron(sine, sine) * (2 / (n + 1))
    np.testing.assert_allclose(transform @ transform.T, np.eye(n * n), atol=1e-12)
    eig1 = (2 - 2 * np.cos(np.pi * index / (n + 1))) / h**2
    eigen = (eig1[:, None] + eig1[None, :]).ravel()
    matrix = np.empty((ng, n * n, n * n))
    sigmas = np.array([water_sigma_tr(1 + (g + .5) * 259 / ng) for g in range(ng)])
    for g in range(ng):
        kappa = dt * .5 * sigmas[g] * eigen / 2
        factor = (1 - kappa) / (1 + kappa)
        matrix[g] = (transform * factor) @ transform.T
    # Check against a direct CN solve of the nodal five-point Laplacian.
    lap1 = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2
    lap = np.kron(lap1, np.eye(n)) + np.kron(np.eye(n), lap1)
    direct_error = 0.
    for g in (0, 191, 442, 499):
        a = dt * sigmas[g] / 4 * lap
        direct = np.linalg.solve(np.eye(n * n) + a, np.eye(n * n) - a)
        direct_error = max(direct_error, float(np.max(np.abs(matrix[g] - direct))))
        np.testing.assert_allclose(matrix[g], direct, atol=2e-13, rtol=2e-13)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as stream:
        stream.write(struct.pack('<ii', n, ng))
        matrix.tofile(stream)
        np.zeros((ng, n * n)).tofile(stream)
    info = {'method': 'Centered five-point FD, zero-boundary DST-I, Crank-Nicolson',
            'material': 'water', 'n': n, 'ng': ng, 'dt_cm': dt,
            'density_g_per_cm3': 1., 'energy_min_MeV': 1., 'energy_length_MeV': 259.,
            'sigma_tr_composition': 'H 0.1111 (A=1), O 0.8889 (A=16)',
            'direct_cn_max_error': direct_error}
    output.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps({'output': str(output), **info}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('energy', type=int, choices=(100, 230))
    build(parser.parse_args().energy)
