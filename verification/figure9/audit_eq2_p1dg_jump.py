"""Audit the electronic hard-loss operator in the Water230 P1 energy basis."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import erf
from scipy.sparse import bmat, csr_matrix, diags

from verify_straggling_theory import electron_density, kinematics, spectrum

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'local_coefficient_audit' / 'eq2_truncation' / 'results' / 'p1dg'
T_FILE = ROOT / 'measured_T_repair' / 'fine_water_T' / 'zero_path_absolute_T.csv'


def assemble(faces, cut, order):
    """Assemble G, and weak moment rows before projection onto P1.

    In cell i, f(E) = f[i,0] + f[i,1]*xi_i(E). The weak balance for a
    hard event is [v(E-W)-v(E)] k(E,W); discard only the gain below cutoff
    and retain its particle/energy moments in an explicit boundary ledger.
    """
    x, w = leggauss(order)
    h = faces[1] - faces[0]
    centers = (faces[:-1] + faces[1:]) / 2
    n = len(centers)
    density = electron_density('water')
    blocks = defaultdict(lambda: np.zeros((2, 2)))
    hard = np.zeros((4, n, 2))  # rate and first three loss moments
    below = np.zeros((3, n, 2))  # escaping 1, E', E'^2
    exact_q2 = np.zeros((n, 2))
    defect = np.zeros((n, 2))
    max_loss = float(kinematics(faces[-1])[2])
    for i, (a, b) in enumerate(zip(faces[:-1], faces[1:])):
        if kinematics(b)[2] <= cut:
            continue
        target_faces = faces[max(0, i - int(np.ceil(max_loss / h))):i + 1]
        # Split the E quadrature where the W limits meet a receiving face.
        outer = [a, b]
        if kinematics(a)[2] < cut:
            outer.append(brentq(lambda e: kinematics(e)[2] - cut, a, b))
        for face in target_faces:
            if a < face + cut < b:
                outer.append(face + cut)
            fn = lambda e: e - kinematics(e)[2] - face
            if fn(a) < 0 < fn(b):
                outer.append(brentq(fn, a, b))
        outer = sorted(set(outer))
        for ea, eb in zip(outer[:-1], outer[1:]):
            for e, ew in zip(ea + (x + 1) * (eb - ea) / 2, w * (eb - ea) / 2):
                wmax = kinematics(e)[2]
                if wmax <= cut:
                    continue
                boundaries = e - target_faces[::-1]
                inner = np.r_[cut, boundaries[(cut < boundaries) & (boundaries < wmax)], wmax]
                left, right = inner[:-1], inner[1:]
                # Log W resolves the W^-2 spectrum near the soft/hard cutoff.
                m = np.log(right / left) / 2
                loss = left[:, None] * np.exp((x + 1) * m[:, None])
                r = density * spectrum(loss, e) * loss * m[:, None] * w * ew
                src = np.array([1., 2 * (e - centers[i]) / h])
                out = e - loss
                dst = np.searchsorted(faces, e - (left + right) / 2) - 1
                moments = np.array([np.sum(r * loss**p) for p in range(4)])
                hard[:, i] += moments[:, None] * src
                exact_q2[i] += (moments[2] - 2 * e * moments[1]) * src
                delta_src = h*h / 12 - (e - centers[i])**2
                defect[i] -= moments[0] * delta_src * src
                blocks[i, i] -= moments[0] * np.outer(src, src)
                for j, rr, ee in zip(dst, r, out):
                    if j < 0:
                        below[:, i] += np.array([np.sum(rr * ee**p) for p in range(3)])[:, None] * src
                    else:
                        de = ee - centers[j]
                        gain = np.array([rr.sum(), rr @ (2 * de / h)])
                        blocks[j, i] += np.outer(gain, src)
                        defect[i] += (rr @ (h*h / 12 - de**2)) * src
    ij = np.array(list(blocks), dtype=int).reshape(-1, 2)
    values = np.array(list(blocks.values())).reshape(-1, 2, 2)
    raw = bmat([[csr_matrix((values[:, u, v], (ij[:, 0], ij[:, 1])), shape=(n, n))
                 for v in range(2)] for u in range(2)], format='csr')
    mass = h * np.r_[np.ones(n), np.full(n, 1/3)]
    generator = diags(1 / mass) @ raw
    pack = lambda z: np.swapaxes(z, -1, -2).reshape(-1, 2*n)
    return generator, pack(hard), pack(below), pack(exact_q2)[0], pack(defect)[0]


def gaussian(faces, center, sigma):
    h = faces[1] - faces[0]
    c = (faces[1:] + faces[:-1]) / 2
    z = (faces - center) / sigma
    m = np.diff(erf(z / np.sqrt(2))) / 2
    p = np.exp(-z*z/2) / np.sqrt(2 * np.pi)
    x = 6 * ((center - c) * m + sigma * (p[:-1] - p[1:])) / (h*h)
    # Start from an admissible spectrum; projection can already make tail cells negative.
    return np.r_[m / h, np.clip(x, -m / h, m / h)] / m.sum()


def audit(faces, cut, order, ds, tab, project_gaussian=True):
    n = len(faces) - 1
    h = (faces[-1] - faces[0]) / n
    c = (faces[1:] + faces[:-1]) / 2
    g, a, tail, true_q2, delta_q2 = assemble(faces, cut, order)
    m0 = h * np.r_[np.ones(n), np.zeros(n)]
    m1 = h * np.r_[c, np.full(n, h/6)]
    m2 = h * np.r_[c*c + h*h/12, c*h/3]
    mass_error = np.max(abs(m0 @ g + tail[0]))
    energy_error = np.max(abs(m1 @ g + a[1] + tail[1]))
    q2_check = np.max(abs(m2 @ g + tail[2] - true_q2 - delta_q2))
    np.testing.assert_allclose(m0 @ g + tail[0], 0, atol=3e-12)
    np.testing.assert_allclose(m1 @ g + a[1] + tail[1], 0, atol=3e-10)
    np.testing.assert_allclose(m2 @ g + tail[2] - true_q2, delta_q2, atol=8e-8)
    # A and B are nonnegative weights of the left/right endpoint basis functions.
    # The linear map from those weights to means must be nonnegative for every input.
    diag = diags(np.ones(n), format='csr')
    step = bmat([[diag, None], [None, diag]], format='csr') + ds*g
    endpoints = bmat([[diag/2, diag/2], [-diag/2, diag/2]], format='csr')
    step_ep = step @ endpoints
    min_avg_entry = min(0., step_ep[:n].data.min(initial=0.))
    min_endpoint_entry = min(0., (step_ep[:n] + step_ep[n:]).data.min(initial=0.),
                             (step_ep[:n] - step_ep[n:]).data.min(initial=0.))
    assert min_avg_entry > -1e-12
    # Average the piecewise-linear input T over each cell, including table knots.
    grid = np.union1d(faces, tab['energy_MeV'])
    values = np.interp(grid, tab['energy_MeV'], tab['straggling_MeV2_per_cm'])
    integral = np.r_[0., np.cumsum(np.diff(grid) * (values[1:] + values[:-1]) / 2)]
    t = np.diff(integral[np.searchsorted(grid, faces)]) / h
    avg_hard2 = a[2, :n] / h
    avg_dg2 = (a[2, :n] + delta_q2[:n]) / h
    row = dict(groups=n, cell_width_MeV=h, Wc_MeV=cut, order=order,
               step_actual_path_cm=ds, mass_residual_max=mass_error,
               energy_residual_max=energy_error, q2_defect_identity_residual_max=q2_check,
               min_cell_mean_map=min_avg_entry, min_endpoint_map=min_endpoint_entry,
               min_physical_T_soft_cell_average=float(np.min(t - avg_hard2)),
               min_effective_T_residual_cell_average=float(np.min(t - avg_dg2)),
               max_cutoff_particle_rate=float(np.max(tail[0, :n] / h)),
               max_cutoff_residual_energy_rate=float(np.max(tail[1, :n] / h)))
    if project_gaussian:
        states = [(f'gaussian_{s:g}_MeV', gaussian(faces, 230., s)) for s in (1., .2)]
        i = np.searchsorted(faces, 230.) - 1
        for tilt in (-1, 0, 1):
            v = np.zeros(2*n)
            v[i], v[i+n] = 1/h, tilt/h
            states.append((f'one_group_tilt_{tilt:+d}', v))
        row['states'] = {}
        for label, f in states:
            y = step @ f
            limited = np.r_[y[:n], np.clip(y[n:], -y[:n], y[:n])]
            t2 = float(a[2] @ f)
            d2 = float(delta_q2 @ f)
            change = limited - y
            first = float(m1 @ change)
            second = float(m2 @ change)
            step_loss = float(ds * (a[1] @ f))
            mass = float(m0 @ y)
            average = float(m1 @ y) / mass
            variance_change = (second - (2*average + first/mass)*first) / mass
            row['states'][label] = dict(hard_T=t2, dg_minus_physical_T=d2,
                relative_hard_T_error_pct=100*d2/t2,
                hard_step_loss_MeV=step_loss,
                min_mean=float(y[:n].min()), min_endpoint=float(np.min(y[:n] - abs(y[n:]))),
                groups_limited=int(np.count_nonzero(abs(limited[n:] - y[n:]) > 1e-12)),
                limiter_energy_change_MeV=first, limiter_fraction_of_hard_step_loss=first/step_loss,
                limiter_q2_change_MeV2=second, limiter_variance_change_MeV2=variance_change)
    return row, (g, a, tail, delta_q2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--groups', type=int, nargs='+', default=[500, 1000, 2000])
    p.add_argument('--cut', type=float, nargs='+', default=[.05, .1])
    p.add_argument('--order', type=int, default=24)
    p.add_argument('--ds', type=float, default=.02)
    args = p.parse_args()
    if min(args.groups) < 10 or any(not 0 < cut < .5 for cut in args.cut) or args.order < 8 or args.ds <= 0:
        p.error('Require >=10 groups, 0 < cut < 0.5 MeV, order >=8 and ds > 0')
    args.out.mkdir(parents=True, exist_ok=True)
    tab = np.genfromtxt(T_FILE, delimiter=',', names=True)
    rows = []
    for n in args.groups:
        for cut in args.cut:
            f = np.linspace(1., 260., n+1)
            r, low = audit(f, cut, args.order, args.ds, tab)
            if n == args.groups[0]:
                _, high = audit(f, cut, 2*args.order, args.ds, tab)
                r['order_doubling_max_difference'] = [float(abs(a-b).max()) for a, b in zip(low, high)]
                for a, b in zip(low, high):
                    assert abs(a-b).max() < 1e-8
            rows.append(r)
            for name, s in r['states'].items():
                print(f'{n=} {cut=} {name}: hard T defect = {s["relative_hard_T_error_pct"]:+.4f}%,'
                      f' min endpoint = {s["min_endpoint"]:.3e}, limiter ΔE = {s["limiter_energy_change_MeV"]:+.3e} MeV')
    boundary = audit(np.linspace(229., 231., 5), .1, args.order, args.ds, tab, False)[0]
    assert boundary['max_cutoff_particle_rate'] > 0 and boundary['max_cutoff_residual_energy_rate'] > 0
    (args.out / 'audit.json').write_text(json.dumps(dict(water230=rows, artificial_cutoff=boundary), indent=2)+'\n')


if __name__ == '__main__':
    main()
