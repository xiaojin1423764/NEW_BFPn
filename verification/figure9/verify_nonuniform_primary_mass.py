"""Check angular CN J-mass against its discrete Dirichlet boundary balance."""
import json

import numpy as np

from verify_angle_nonuniform import geometry
from verify_nonuniform_primary_accuracy import OUT
from run_low_energy_stopping_audit import write


def main():
    checks = []
    for n, alpha in ((11, 0.), (41, 3.), (61, 3.)):
        folder = OUT/f'verification/n{n}_alpha{alpha:g}'
        _, area, q, D = geometry(n, alpha)
        old = np.fromfile(folder/'input.bin').reshape(5, 3, n*n)*np.sqrt(q)
        new = np.fromfile(folder/'output.bin').reshape(5, 3, n*n)*np.sqrt(q)
        M = area/q**2
        interior = np.ones((n, n), dtype=bool)
        interior[[0, -1], :] = False
        interior[:, [0, -1]] = False
        rowsum = np.asarray(D.sum(axis=1)).ravel()
        constant_residual = float(abs(rowsum[interior.ravel()]).max())
        assert constant_residual < 1e-12
        balance_errors = []
        for g, s in enumerate(np.fromfile(folder/'sigma.bin')):
            change = (new[g]-old[g])@M
            boundary = .005*s*np.asarray(D@(new[g]+old[g]).T).sum(axis=0)
            scale = np.sum(abs(old[g])*M, axis=1)
            error = abs(change-boundary)/scale
            # The forward mass error is amplified relative to the PCG L2
            # residual on concentrated delta inputs. Verify the bound from
            # the actual algebraic residual, rather than assume equal norms.
            residual = M[:, None]*(old[g]-new[g]).T + .005*s*D@(old[g]+new[g]).T
            bound = np.sqrt(n*n)*np.linalg.norm(residual, axis=0)/scale
            assert np.all(error <= bound+1e-12)
            assert error.max() < 1e-8
            balance_errors.extend(error.tolist())
        checks.append({'n': n, 'alpha': alpha,
                       'interior_constant_stiffness_residual': constant_residual,
                       'max_relative_J_mass_boundary_balance_error': max(balance_errors)})
    write(OUT/'mass_balance_verification.json', {'complete': True,
          'definition': 'J-weighted mass change equals CN discrete Dirichlet boundary removal; signed inputs retained.',
          'acceptance': 'Relative mass-balance defect <1e-8 and within the actual PCG residual norm bound.',
          'checks': checks})
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
