#!/usr/bin/env python3
"""Recompute Bone230 removal, loaded source moments and dose from read-only archives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
RUN = RESULTS / 'sigma101-mirror-dual-20261223-source-aware/bone230/gpu/radial/C/radial'
CAL = HERE.parent / 'figure9/results/sigma101-material-cases-20261217/fluka/calibration/bone'
RAW = RESULTS / 'bone230-dual-fixed-primary-secondary-audit/idd_fixed_primary_dual_audit.csv'
DENSITY, DX, DG, NA = 1.757, .02, .518, 169
E = 1 + (np.arange(500) + .5) * DG


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def csv(path):
    return np.genfromtxt(path, delimiter=',', names=True)


def maxabs(x):
    return float(np.max(np.abs(x)))


def removal(manifest):
    table = np.loadtxt(manifest['environment']['BFPN_WATER230_PRIMARY_SIGMA101'])
    paths, counts, weights, per_seed = [], [], [], []
    for seed in ('1240703', '2240703'):
        folder = CAL / seed
        meta = json.loads((folder/'manifest.json').read_text())
        for tag in ('PRIMARY_REMOVAL', 'NUCLEAR_EVENTS'):
            name = f'lineage001_{tag}.csv'
            assert digest(folder/name) == meta['files'][name]
        path = csv(folder/'lineage001_PRIMARY_REMOVAL.csv')
        events = np.loadtxt(folder/'lineage001_NUCLEAR_EVENTS.csv', delimiter=',', skiprows=1)
        events = events[events[:, 2] == 101]
        g = np.floor((events[:, 7]-1)/DG).astype(int)
        count = np.bincount(g, minlength=500)
        weight = np.bincount(g, weights=events[:, 8], minlength=500)
        np.testing.assert_array_equal(count, path['inelastic_101_count'])
        np.testing.assert_allclose(weight, path['inelastic_101_weighted'], rtol=2e-12)
        paths.append(path['track_length_cm'])
        counts.append(count)
        weights.append(weight)
        per_seed.append({'seed': int(seed), 'events_101': int(count.sum()), 'path_cm': float(paths[-1].sum())})
    group_sum = lambda x: np.sum(x, axis=0).reshape(25, 20).sum(axis=1)
    l, n, w = map(group_sum, (paths, counts, weights))
    fit = (n >= 200) & (1 + DG*20*np.arange(25) >= 11)
    mid = E.reshape(25, 20).mean(axis=1)[fit]
    use = (E >= mid[0]) & (E <= mid[-1])
    original = np.loadtxt(next(p for p in manifest['inputs_sha256'] if p.endswith('/BFPn_CPU_Solver/bone/cross_total.txt')))
    rebuilt = original.copy()
    rebuilt[use] = np.interp(E[use], mid, w[fit]/l[fit])
    coeff = csv(RUN/'sigma101_coefficients.csv')
    np.testing.assert_allclose(rebuilt, table, rtol=3e-12, atol=1e-15)
    np.testing.assert_array_equal(table, coeff['primary_loss'])
    np.testing.assert_array_equal(original, coeff['secondary_loss'])
    j = int(np.argmin(abs(E-230.)))
    active = int(np.argmin(abs(E.reshape(25,20).mean(axis=1)-230)))
    return dict(seeds=per_seed, coverage_MeV=mid[[0, -1]].tolist(), override_groups=int(use.sum()),
                original_fallback_groups=int((~use).sum()), max_abs_rebuild_cm_inverse=maxabs(rebuilt-table),
                beam_group_center_MeV=E[j], sigma101_beam_cm_inverse=table[j], old_secondary_beam_cm_inverse=original[j],
                closest_coarse_seed_rates_cm_inverse=[float(wt.reshape(25,20)[active].sum()/lt.reshape(25,20)[active].sum()) for wt,lt in zip(weights,paths)])


def runtime_source(manifest):
    with Path(manifest['environment']['BFPN_JOINT_BIRTH_SOURCE']).open('rb') as handle:
        magic, ng, nu, nv, nb, families = np.fromfile(handle, '<i4', 6)
        assert (magic, ng, nu, nv, families) == (812303, 500, 13, 13, 5)
        k = np.fromfile(handle, '<f4', nb*ng*ng).reshape(nb, ng, ng).astype(float)
        a = np.fromfile(handle, '<f4', nb*NA*NA).reshape(nb, NA, NA).astype(float)
        rates = np.fromfile(handle, '<f8').reshape(ng, NA, 5, 2)
    u, v = np.meshgrid(np.arange(-6, 7)/7, np.arange(-6, 7)/7)
    mu = (1 + u.ravel()**2 + v.ravel()**2)**(-.5)
    # Per physical mother path: undo incoming J*sqrt(q)=mu_i^2 from the
    # projected operator, and integrate outgoing J=mu_o^3 against its rows.
    angular = (a @ mu**3) / mu**2
    predicted = np.stack((k.sum(axis=1).T @ angular, np.einsum('o,boi->ib', E, k) @ angular), axis=-1)
    np.testing.assert_allclose(predicted, rates[:, :, 4, :], rtol=2e-7, atol=1e-12)
    np.testing.assert_allclose(rates[:, :, 0], rates[:, :, 1:].sum(axis=2), rtol=1e-12, atol=1e-12)
    births, cn = (csv(RUN/f'{f}.csv') for f in ('joint_birth_ledger', 'cn_energy_ledger'))
    first, second = cn[cn['secondary'] == 0], cn[cn['secondary'] == 1]
    for stage in (first, second):
        assert len(stage) == 4000
        np.testing.assert_allclose(stage['energy_new']-stage['energy_old'],
            stage['dt']*(stage['source_energy'] - (stage['removal_old']+stage['removal_new'])/2), atol=3e-10, rtol=0)
    np.testing.assert_array_equal(births['dx_cm'], second['dt'])
    for moment in ('N', 'E'):
        np.testing.assert_allclose(births['gpu_'+moment], births['transported_'+moment], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(births['gpu_E'], second['source_energy'], rtol=2e-7, atol=1e-11)
    transport = csv(RUN/'transport_angle_ledger.csv')
    assert len(transport) == 4000
    # These stage differences include numerical chart/box loss; they cannot
    # distinguish physical escape, and the final spherical mask is not logged.
    s = transport[transport['secondary'] == 1]
    return dict(band_count=int(nb), checked_incoming_group_directions=int(ng*NA),
        full_binary_rate_error_cm_inverse=maxabs(predicted[...,0]-rates[:,:,4,0]),
        full_binary_energy_rate_error_MeV_per_cm=maxabs(predicted[...,1]-rates[:,:,4,1]),
        GPU_max_step_rate_difference_cm_inverse=maxabs(births['gpu_N']-births['transported_N']),
        GPU_max_step_energy_rate_difference_MeV_per_cm=maxabs(births['gpu_E']-births['transported_E']),
        max_source_to_CN_MeV_per_cm=maxabs(births['gpu_E']-second['source_energy']),
        CN_max_abs_MeV={key:maxabs(st['cn_residual']) for key,st in [('primary',first),('secondary',second)]},
        born_number_per_primary={key:float(births['dx_cm']@births[key+'_N']) for key in ('all','cutoff','backward','outside_chart','transported')},
        born_MeV_per_primary={key:float(births['dx_cm']@births[key+'_E']) for key in ('all','cutoff','backward','outside_chart','transported','gpu')},
        secondary_stage_net_MeV=dict(first_lateral=float(sum(s['energy_after_transport1']-s['energy_before'])),
            angle_and_mid_sphere_mask=float(sum(s['energy_after_angle']-s['energy_after_transport1'])),
            second_lateral=float(sum(s['energy_after_transport2']-s['energy_after_angle']))))


def dose_components_ab(manifest):
    """Return P0, Lp, S0, Ls and Q101 separately on the AB grid."""
    files = ['sphere_dose_planes', 'sphere_dose_primary_loss_once_planes', 'sphere_dose_source_aware_planes']
    a,b,c = (np.loadtxt(RUN/f'{name}.csv', delimiter=',', skiprows=1) for name in files)
    np.testing.assert_array_equal(a[:,:3], b[:,:3])
    np.testing.assert_array_equal(a[:,:3], c[:,:3])
    np.testing.assert_array_equal(a[:,3], c[:,3])
    np.testing.assert_allclose(a[:,4]-c[:,4], c[:,5], rtol=1e-11, atol=1e-13)
    p, lp, s, ls = b[:,3], a[:,3]-b[:,3], b[:,4]-a[:,3], a[:,4]-b[:,4]
    parts = np.stack((p,lp,s,ls,c[:,5]),axis=1)
    # Independent AB projection: the CDF of two uniform offsets (a beam slab
    # and one transverse cell) via inclusion-exclusion of integrated ramps.
    geom = manifest['geometry']
    k,h = np.asarray(geom['rotation_columns'])[:2,0]
    w,v = abs(k)*DX,abs(h)*8/15
    x0 = geom['C'][0]+geom['radius_cm']+k*(a[:,0]-DX/2)+h*a[:,1]-(w+v)/2
    xbin = np.arange(2001)*DX
    ix = np.floor(x0/DX).astype(int)
    t = xbin[np.clip(ix[:,None]+np.arange(9),0,2000)]-x0[:,None]
    ss = lambda x: np.maximum(x,0.)**2
    cdf = np.clip((ss(t)-ss(t-w)-ss(t-v)+ss(t-w-v))/(2*w*v),0,1)
    cdf[t >= w+v] = 1
    bins = np.clip(ix[:,None]+np.arange(8),0,1999)
    f = np.maximum(np.diff(cdf, axis=1),0.)
    f /= f.sum(axis=1, keepdims=True)
    ab = np.stack([np.bincount(bins.ravel(), (f*value[:,None]).ravel(), minlength=2000) for value in parts.T], axis=1)
    np.testing.assert_allclose(ab.sum(axis=0), parts.sum(axis=0), rtol=5e-13)
    return ab.T


def dose(manifest):
    p,lp,s,ls,q = dose_components_ab(manifest)
    ab = np.stack((p,lp,s,ls,q), axis=1)
    published = csv(RUN/'idd_source_aware.csv')
    np.testing.assert_allclose(p, published['baseline_primary'], rtol=0, atol=1e-7)
    np.testing.assert_allclose(p+lp+s+ls-q, published['total_source_aware'], rtol=0, atol=1e-7)
    independent = csv(RAW)
    np.testing.assert_array_equal(independent['desktop_total'], published['total_source_aware'])
    np.testing.assert_allclose(s+ls, independent['GPU_transported_secondary'], rtol=0, atol=1e-7)
    plateau = independent['AB_depth_cm'] < 18
    ref = published['FLUKA_DOSE']
    to_mev = DX*DENSITY
    stats = {}
    for name, val in [('eq10_8_plus_10_9_with_loaded_sigma',p+lp+s+ls), ('desktop_total',p+lp+s+ls-q),
                      ('primary_continuous',p), ('fixed_primary_local101',independent['fixed_primary_local101'])]:
        target = published['FLUKA_BEAMPART'] if name == 'primary_continuous' else ref
        err = 100*(val/val.max()-target/target.max())
        stats[name] = dict(integral_gap_0_18_MeV_per_primary=float((val-target)[plateau].sum()*to_mev),
            peak_normalized_MAE_pp=float(np.mean(abs(err[plateau]))),peak_normalized_RMSE_pp=float(np.sqrt(np.mean(err[plateau]**2))))
    return dict(AB_to_published_max_abs={'primary': maxabs(p-published['baseline_primary']),
                'total': maxabs(p+lp+s+ls-q-published['total_source_aware'])},
        component_0_18_MeV_per_primary=dict(zip(('P0','Lp','S0','Ls','Q101'),(ab[plateau].sum(axis=0)*to_mev).tolist())),
        full_source_debit_MeV_per_primary=float(q.sum()*to_mev), metrics_0_18=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((RUN/'run_manifest.json').read_text())
    assert manifest['status'] == 'complete'
    assert digest(manifest['command'][0]) == manifest['binary_sha256']
    assert all(digest(name) == checksum for name, checksum in manifest['inputs_sha256'].items())
    desktop = Path('/home/xiaojin/桌面/water230_sigma101_T_idd.pdf')
    desktop_before = digest(desktop) if desktop.is_file() else None
    replay = json.loads((RESULTS/'bone230-dual-fixed-primary-gpu-omitted-source/status.json').read_text())
    src = Path(manifest['command'][0]).parents[1]/'source/src'
    archive_sources = {name:digest(src/name) for name in ('bfpm_solver.cu', 'joint_birth_source.cuh')}
    assert archive_sources['bfpm_solver.cu'] == replay['archived_solver_sha256']
    assert archive_sources['joint_birth_source.cuh'] == replay['archived_joint_sha256']
    result = dict(binary_sha256=manifest['binary_sha256'], archive_sources=archive_sources,
        input_hashes_verified=len(manifest['inputs_sha256']),
        desktop_sha256=desktop_before, removal=removal(manifest), runtime_source=runtime_source(manifest),
        dose=dose(manifest))
    if desktop_before is not None:
        assert digest(desktop) == desktop_before
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
