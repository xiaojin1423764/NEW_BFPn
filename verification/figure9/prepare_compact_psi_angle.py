"""Write separable centered-FD/DST-I CN factors for the bone230 psi probe."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np

from prepare_sine_galerkin_angle import bone_sigma_tr


def build(n, output):
    ng, dt, density = 500, 0.02, 1.757
    h = 2.0 / (n + 1)
    index = np.arange(1, n + 1, dtype=np.float64)
    transform = np.sqrt(2.0 / (n + 1)) * np.sin(np.pi * np.outer(index, index) / (n + 1))
    eigen = (2.0 - 2.0 * np.cos(np.pi * index / (n + 1))) / h**2
    eigen_2d = (eigen[:, None] + eigen[None, :]).ravel()
    factor = np.empty((ng, n * n), dtype=np.float64)
    for g in range(ng):
        energy = 1.0 + (g + 0.5) * 259.0 / ng
        kappa = dt * 0.5 * density * bone_sigma_tr(energy) * eigen_2d / 2.0
        factor[g] = (1.0 - kappa) / (1.0 + kappa)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as stream:
        stream.write(struct.pack('<ii', n, ng))
        transform.tofile(stream)
        factor.tofile(stream)
    output.with_suffix('.json').write_text(json.dumps({
        'n': n, 'ng': ng, 'dt_cm': dt, 'density': density,
        'format': 'int32 n, int32 ng, float64 T[n,n], float64 factor[ng,n,n]',
        'operator': 'Dirichlet centered 5-point Laplacian, DST-I, CN',
    }, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('angle', type=int, choices=(11, 21, 41))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    build(args.angle, args.output or Path('/tmp/new-bfpn-psi-order-angle') / f'bone230_n{args.angle}.bin')
