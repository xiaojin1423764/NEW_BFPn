"""Audit Eq. (2) with the existing axial FLUKA histories; no transport runs."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


AUDIT = Path(__file__).resolve().parent / 'local_coefficient_audit'
BATCH = 5000  # consecutive simulated histories, before any event selection
PROBE_SCALES = (0.5, 1.0, 3.0)  # MeV
COLUMNS = ('history,energy_in,energy_out,path_cm,continuous_MeV,ux,uy,uz,'
           'vx,vy,vz,z_out,weight,elastic100,inelastic101,delta103,other,n_exit')


def select_runs(root):
    selected = {}
    for folder in sorted(root.glob('e*_t*_n*_s*')):
        if not (folder / 'status.json').is_file():
            continue
        status = json.loads((folder / 'status.json').read_text())
        if not status.get('complete'):
            continue
        run = json.loads((folder / 'manifest.json').read_text())
        # Early exact_mass water manifests predate the material field.
        if run.get('material', 'water') != 'water':
            continue
        key = run['energy_MeV'], run['thickness_cm'], run['seed']
        if key not in selected or run['histories'] > selected[key][1]['histories']:
            selected[key] = folder, run, status
    if not selected:
        raise ValueError(f'No complete water thin foils under {root}')
    return selected


def load_run(folder, run, status):
    path = folder / 'local001_LOCAL.csv'
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != status['csv_sha256']:
            raise ValueError(f'Unexpected CSV digest: {path}')
        f.seek(0)
        if f.readline().decode().strip() != COLUMNS:
            raise ValueError(f'Unexpected CSV columns: {path}')
        a = np.loadtxt(f, delimiter=',')
    h, ein, _, _, _, ux, uy, uz, *_ = a.T
    direction = run.get('direction', [0, 0, 1])
    if (len(a) != run['histories'] or len(a) % BATCH
            or not np.array_equal(h, np.arange(1, len(a) + 1))
            or not np.isfinite(a).all() or not np.allclose(ein, run['energy_MeV'])
            or not all(np.allclose(v, d, atol=1e-12, rtol=0)
                       for v, d in zip((ux, uy, uz), direction))):
        raise ValueError(f'Expected complete, monoenergetic, fixed direction history batches: {path}')
    return a


def batch_sums(a, thickness):
    _, ein, eout, path, cont, ux, uy, uz, vx, vy, vz, zout, weight, el, ine, dl, other, n = a.T
    forward = (n == 1) & (vz > 0) & np.isclose(zout, thickness, rtol=0, atol=1e-12)
    keep = forward & (el == 0) & (ine == 0) & (other == 0)
    if not (np.all(weight[keep] == 1) and np.all(path[keep] > 0)):
        raise ValueError('Expected positive paths and unit weights for selected histories')
    # Subtract the nominal thickness before covariance calculations to avoid
    # cancelling two nearly equal uncentered path moments.
    angle = 1 - (ux*vx + uy*vy + uz*vz)
    loss, excess = ein - eout, path - thickness
    for label, mask, inc in [('no_nuclear', keep, loss),
                             ('no_discrete', keep & (dl == 0), loss),
                             ('continuous_same_histories', keep, cont)]:
        rows = []
        for i in range(0, len(a), BATCH):
            sl = slice(i, i + BATCH)
            m = mask[sl]
            x, y, z = inc[sl][m], angle[sl][m], excess[sl][m]
            d = (dl[sl][m] > 0)
            xd = x[d]
            rows.append([len(x), x.sum(), (x*x).sum(), (x*x*x).sum(),
                         y.sum(), (y*y).sum(), z.sum(), (z*z).sum(),
                         (x*y).sum(), (x*z).sum(), (y*z).sum(),
                         len(xd), xd.sum(), (xd*xd).sum(), (xd*xd*xd).sum(),
                         *(np.expm1(-x/scale).sum() for scale in PROBE_SCALES)])
        yield label, np.asarray(rows), float(inc[mask].max())


def describe(sums, thickness):
    n, x, x2, x3, y, y2, z, z2, xy, xz, yz, nd, xd, xd2, xd3, *probes = sums.T
    mx, my, mz = x/n, y/n, z/n
    vx, vy, vz = x2/n - mx**2, y2/n - my**2, z2/n - mz**2
    cxy, cxz, cyz = xy/n - mx*my, xz/n - mx*mz, yz/n - my*mz
    k3 = x3/n - 3*mx*x2/n + 2*mx**3
    sk3delta = (xd3 - 3*mx*xd2 + 3*mx**2*xd - nd*mx**3)/n
    path = thickness + mz
    result = dict(S=mx/path, T=vx/path, K3=k3/path, K3_over_3T=k3/(3*vx),
                  skew=k3/vx**1.5, path_excess_frac=mz/thickness,
                  mixed=cxy/path, corr=cxy/np.sqrt(vx*vy),
                  partial_corr=(cxy - cxz*cyz/vz)/np.sqrt((vx - cxz**2/vz)*(vy - cyz**2/vz)),
                  delta_frac=nd/n, delta_K3_frac=sk3delta/k3)
    for scale, m in zip(PROBE_SCALES, probes):
        measured = np.log1p(m/n) + mx/scale
        quadratic = vx/(2*scale**2)
        result[f'probe_rel_gap_L{scale:g}'] = (quadratic - measured)/quadratic
        result[f'probe_abs_gap_L{scale:g}'] = quadratic - measured
    return result


def free_electron_scale(energy):
    """a3/(3 a2), integrated from the same spectrum as verify_straggling_theory."""
    m, me = 938.2720813, 0.51099895
    gamma = 1 + energy/m
    beta2 = 1 - gamma**-2
    wmax = 2*me*beta2*gamma**2/(1 + 2*gamma*me/m + (me/m)**2)
    spin = wmax**2/(2*(gamma*m)**2)
    return wmax, wmax*(1/2 - beta2/3 + spin/4)/(3*(1 - beta2/2 + spin/3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=AUDIT / 'exact_mass')
    parser.add_argument('--output', type=Path, default=AUDIT / 'eq2_truncation')
    args = parser.parse_args()
    grouped = defaultdict(list)
    sources = []
    for (e, t, seed), (folder, run, status) in sorted(select_runs(args.input).items()):
        for label, batches, max_loss in batch_sums(load_run(folder, run, status), t):
            grouped[e, t, label].append((seed, batches, max_loss))
        sources.append(dict(folder=folder.name, energy=e, thickness=t, seed=seed,
                            histories=run['histories'], csv_sha256=status['csv_sha256']))
    pooled, per_seed = [], []
    for (e, t, label), parts in sorted(grouped.items()):
        hd = dict(energy=e, thickness=t, sample=label)
        for seed, batches, max_loss in parts:
            s = batches.sum(axis=0)
            per_seed.append(dict(**hd, seed=seed, n=int(s[0]), histories=len(batches)*BATCH,
                                 max_loss=max_loss, **describe(s, t)))
        batches = np.concatenate([p[1] for p in parts])
        s = batches.sum(axis=0)
        values = describe(s, t)
        # Delete one equal-size block of original histories per replicate.
        jk = describe(s - batches, t)
        se = {k+'_se': np.std(v, ddof=0)*np.sqrt(len(batches) - 1) for k, v in jk.items()}
        wmax, free = free_electron_scale(e)
        pooled.append(dict(**hd, seeds=len(parts), n=int(s[0]), histories=len(batches)*BATCH,
                           max_loss=max(p[2] for p in parts), Wmax=wmax, free_K3_over_3T=free,
                           **values, **se))
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, data in [('pooled.csv', pooled), ('per_seed.csv', per_seed), ('inputs.csv', sources)]:
        with (args.output / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f'{len(sources)} inputs, {sum(r["histories"] for r in sources):,} histories')
    for r in pooled:
        if r['sample'] == 'no_nuclear':
            print(f'{r["energy"]:3g} MeV {r["thickness"]:6g} cm: '
                  f'K3/(3T)={r["K3_over_3T"]:.5f} ± {r["K3_over_3T_se"]:.5f} MeV, '
                  f'partial r={r["partial_corr"]:+.4f} ± {r["partial_corr_se"]:.4f}')


if __name__ == '__main__':
    main()
