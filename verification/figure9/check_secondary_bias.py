"""Source law audit and isolated secondary energy/angular sensitivity controls."""
import csv
import json
import os
import shutil
import subprocess
import time

import numpy as np
from scipy.integrate import quad

from run_low_energy_stopping_audit import ROOT, digest, write

OUT = ROOT/'three_bias_sources_checked/secondary'
BASE = ROOT/'three_bias_sources_checked/energy_ledger/coupled_no_transport_baseline'
FULL = ROOT/'water230_nonuniform_full_verified/n41_alpha3'


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    m = json.loads((FULL/'run_manifest.json').read_text())
    data = np.loadtxt(m['command'][m['command'].index('--secondary-data')+1]+'/data_cross.txt')
    kernel = np.genfromtxt(FULL/'secondary_kernel_audit.csv', delimiter=',', names=True)
    weak = np.genfromtxt(FULL/'weak_source_energy_audit.csv', delimiter=',', names=True)
    assert data.shape == (499, 3)  # production direct-copy branch at Ng500
    rows = []
    grid_rows = []
    for energy in (50, 100, 150, 200, 220, 230):
        i = int(np.argmin(abs(kernel['E_mid_MeV']-energy)))
        k, b = data[i, :2]
        target = k*(k+1)*b*b
        # At central incoming angle production resolved-row weights are
        # theta^(k-1) exp(-theta/b) du dv.  Under r=tan(theta),
        # du dv = 2*pi*tan(theta)*sec(theta)^2*dtheta, not dtheta.
        # Radius <=45 deg lies inside square [-1,1]^2; for these narrow laws
        # omitted outer corners carry negligible weight. Compare same cap.
        def density(t):
            return np.exp((k-1)*np.log(t)-t/b) if t > 0 else 0.
        def jac(t):
            r = np.deg2rad(t)
            return np.tan(r)/(np.cos(r)**2)
        norm = quad(lambda t: density(t)*jac(t), 0, 45, epsabs=1e-12)[0]
        resolved_m2 = quad(lambda t: t*t*density(t)*jac(t), 0, 45, epsabs=1e-12)[0]/norm
        rows.append({'E_MeV': float(kernel['E_mid_MeV'][i]), 'shape': float(k), 'scale_deg': float(b),
                     'mu_loss_MeV': float(weak['mu_MeV'][i]),
                     'mean_output_MeV': float(weak['mean_output_MeV'][i]),
                     'source_to_loss_rate_ratio': float(kernel['source_to_loss_sigma_ratio'][i]),
                     'radial_gamma_target_m2_deg2': float(target),
                     'production41_mean_row_m2_deg2': float(kernel['p2_discrete_m2_deg2'][i]),
                     'production41_subcell_rows': int(kernel['p2_subcell_rows'][i]),
                     'resolved_center_continuum_m2_deg2': float(resolved_m2),
                     'resolved_to_target_ratio': float(resolved_m2/target)})
        for n in (41, 61, 101, 201, 401, 801):
            nodes = np.sinh(3*np.linspace(-1, 1, n+2))/np.sinh(3)
            widths = (nodes[2:]-nodes[:-2])/2
            u, v = np.meshgrid(nodes[1:-1], nodes[1:-1])
            theta = np.rad2deg(np.arctan(np.hypot(u, v)))
            neighbour_m2 = np.rad2deg(np.arctan(nodes[n//2+2]))**2
            if neighbour_m2 > target:
                before, after, retained, entries = target, target, 1., 5
                branch = 'subcell'
            else:
                with np.errstate(divide='ignore', invalid='ignore'):
                    prob = theta**(k-1)*np.exp(-theta/b)*np.outer(widths, widths)
                prob[~np.isfinite(prob)] = 0
                prob /= prob.sum()
                before = float(np.sum(prob*theta**2))
                best_theta2 = float(theta.flat[int(prob.argmax())]**2)
                prob[prob < .001] = 0  # production Numerics::KERNEL_THRESHOLD
                retained = float(prob.sum()); entries = int(np.count_nonzero(prob))
                after = float(np.sum(prob*theta**2)/retained) if retained else best_theta2
                if not retained:
                    entries = 1
                branch = 'resolved' if retained else 'fallback_single_direction'
            grid_rows.append({'E_MeV': float(kernel['E_mid_MeV'][i]), 'n': n, 'branch': branch,
                              'target_m2_deg2': float(target), 'prethreshold_m2_deg2': before,
                              'production_m2_deg2': after, 'retained_before_renormalization': retained,
                              'nonzero_entries': entries})
    with (OUT/'source_law_audit.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (OUT/'angular_center_grid_audit.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0])); w.writeheader(); w.writerows(grid_rows)
    # Compare central-row predictions against actual production CSC payload,
    # saved by the earlier verified coupled smoke run, not a rebuilt kernel.
    dump = ROOT/'water230_nonuniform_full_verified/n41_alpha3_smoke'
    na = 41**2; center = na//2
    ptr = np.fromfile(dump/'angle_source_ptr.bin', dtype=np.int32).reshape(500, na+1)
    idx = np.memmap(dump/'angle_source_idx.bin', dtype=np.int32, mode='r')
    val = np.memmap(dump/'angle_source_values.bin', dtype=np.float64, mode='r')
    area = np.fromfile(dump/'angle_area_ratio.bin', dtype=np.float64)
    omega = np.fromfile(dump/'angle_physical_nodes.bin', dtype=np.float64).reshape(na, 2)
    theta2 = np.rad2deg(np.arctan(np.hypot(omega[:, 0], omega[:, 1])))**2
    actual = []
    for row in rows:
        g = int(np.argmin(abs(kernel['E_mid_MeV']-row['E_MeV'])))
        prob = np.zeros(na)
        for out in range(na):
            lo, hi = ptr[g, out:out+2]
            keep = idx[lo:hi] == center
            prob[out] = val[lo:hi][keep].sum()*area[out]/area[center]
        predicted = next(r['production_m2_deg2'] for r in grid_rows if r['E_MeV'] == row['E_MeV'] and r['n'] == 41)
        measured = float(prob@theta2)
        np.testing.assert_allclose(prob.sum(), 1, atol=3e-14, rtol=0)
        np.testing.assert_allclose(measured, predicted, atol=1e-10, rtol=1e-10)
        actual.append({'E_MeV': row['E_MeV'], 'actual_center_m2': measured,
                       'independent_center_m2': predicted, 'mass': float(prob.sum())})
    write(OUT/'production_center_validation.json', {'complete': True, 'rows': actual,
          'payload_sha256': {p.name: digest(p) for p in dump.glob('angle_*.bin')}})
    write(OUT/'source_law_audit.json', {'rows': rows,
          'interpretation': 'Conditional on theta parameters representing a radial Gamma law (as existing moment-fitting script does). Subcell rows preserve Gamma second moment; resolved rows sample Gamma-shaped density in projected area. They approach different angular laws.',
          'provenance_limit': 'The exact command/event records that generated the active 20260903 table are absent; no claim that source excludes/includes leading protons can be established from its filename.'})
    print(json.dumps(rows, indent=2), flush=True)


def run():
    assert (BASE/'run_manifest.json').exists()
    template = json.loads((BASE/'run_manifest.json').read_text())
    src = template['command'][template['command'].index('--secondary-data')+1]
    for label, col, factor in (('P1_loss_mean_x10', 2, 10), ('P2_scale_x3', 1, 3)):
        folder = OUT/label; folder.mkdir(exist_ok=True)
        if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
            continue
        tables = folder/'input'; tables.mkdir(exist_ok=True)
        shutil.copyfile(src+'/cross_total.txt', tables/'cross_total.txt')
        data = np.loadtxt(src+'/data_cross.txt'); data[:, col] *= factor
        np.savetxt(tables/'data_cross.txt', data, fmt='%.17g')
        command = template['command'].copy()
        command[command.index('--output-dir')+1] = str(folder)
        command[command.index('--secondary-data')+1] = str(tables)
        env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
        env.update(OPENBLAS_NUM_THREADS='1', BFPN_ANGLE_MESH_ALPHA='3')
        write(folder/'run_manifest.json', {**template, 'command': command,
              'diagnostic_only': True, 'data_cross_column': col, 'multiplier': factor,
              'input_hashes': {str(p): digest(p) for p in tables.iterdir()}})
        write(folder/'status.json', {'complete': False})
        start = time.monotonic(); print('Start '+label, flush=True)
        with (folder/'run.log').open('w') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        a = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        b = np.genfromtxt(BASE/'dose_components_audit.csv', delimiter=',', names=True)
        assert len(a) == 2000 and all(np.isfinite(a[k]).all() for k in a.dtype.names)
        for key in ('primary_material', 'primary_continuous', 'primary_stopping'):
            np.testing.assert_array_equal(a[key], b[key])
        audits = [dict(v.split('=', 1) for v in line.split() if '=' in v)
                  for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
        assert len(audits) == 2
        for item in audits:
            assert float(item['max_true_rel']) < 1e-9
            assert all(int(item[k]) == 0 for k in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'))
        write(folder/'status.json', {'complete': True, 'seconds': time.monotonic()-start,
              'primary_identical': True, 'pcg_audits': audits})
        print('Finish '+label, flush=True)


def analyze():
    rows = []
    for label, folder in [('baseline', BASE)]+[(s, OUT/s) for s in ('P1_loss_mean_x10', 'P2_scale_x3')]:
        d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        x, sec = d['depth_cm'], d['secondary_material']
        remainder = d['primary_material']-d['primary_continuous']+sec
        rows.append({'case': label, 'secondary_peak': float(sec.max()),
                     'secondary_peak_depth_cm': float(x[sec.argmax()]),
                     'secondary_integral': float(np.trapezoid(sec, x)),
                     'model_total_minus_continuous_integral': float(np.trapezoid(remainder, x)),
                     'model_total_minus_continuous_peak': float(remainder.max()),
                     'model_total_minus_continuous_peak_depth': float(x[remainder.argmax()])})
    write(OUT/'summary.json', {'complete': True, 'metrics': rows,
          'scope': 'Coupled two-population no-transverse control. Only P1 or P2 changed; source rates and primary fixed. Factors 10/3 deliberately probe mechanism, not physical estimates.'})
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    audit(); run(); analyze()
