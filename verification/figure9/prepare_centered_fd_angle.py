"""Precompute the BFPn_GPU DST-I centered-difference CN angle step."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np

from prepare_sine_galerkin_angle import bone_sigma_tr


def build(n, output, dt=0.02):
    ng, density, energy_min, length_e = 500, 1.757, 1.0, 259.0
    h = 2 / (n + 1)
    indices = np.arange(1, n + 1)
    sine = np.sin(np.pi * np.outer(indices, indices) / (n + 1))
    transform = np.kron(sine, sine) * (2 / (n + 1))
    assert np.max(np.abs(transform @ transform.T - np.eye(n * n))) < 1e-12
    eigen_1d = (2 - 2 * np.cos(np.pi * indices / (n + 1))) / h**2
    eigen = (eigen_1d[:, None] + eigen_1d[None, :]).ravel()
    matrix = np.empty((ng, n * n, n * n), dtype=np.float64)
    for g in range(ng):
        energy = energy_min + (g + .5) * length_e / ng
        kappa = dt * .5 * density * bone_sigma_tr(energy) * eigen / 2
        factor = (1 - kappa) / (1 + kappa)
        # Input node first, output node second, matching the CUDA kernel.
        matrix[g] = (transform * factor) @ transform.T
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as file:
        file.write(struct.pack('<ii', n, ng))
        matrix.tofile(file)
        np.zeros((ng, n * n), dtype=np.float64).tofile(file)
    info = {
        'method': 'BFPn_GPU nodal 5-point centered Laplacian, DST-I and Crank-Nicolson',
        'n': n, 'ng': ng, 'dt_cm': dt, 'density_g_per_cm3': density,
        'energy_min_mev': energy_min, 'energy_length_mev': length_e,
        'matrix_storage': 'input-major, output-minor',
    }
    output.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps({'output': str(output), **info}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angle', type=int, choices=(11, 21), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dt', type=float, default=0.02,
                        help='Depth step in cm (bone100: 0.005; bone230: 0.02)')
    args = parser.parse_args()
    if args.dt <= 0:
        parser.error('--dt must be positive')
    build(args.angle, args.output or Path('/tmp/new-bfpn-centered-fd-angle') / f'bone230_n{args.angle}.bin', args.dt)
