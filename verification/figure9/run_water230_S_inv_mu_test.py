"""Isolated extra 1/mu on S in the active full-metric energy advance."""
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from run_low_energy_stopping_audit import digest, write
from verify_stopping_derivative import function

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'eq112_113_weak_reference_secondary/water230_pcg_psi_order'
OUT = ROOT/'water230_S_inv_mu_test'
SOURCE = OUT/'source'


def prepare():
    OUT.mkdir(exist_ok=True)
    expected = {}
    for p in (BASE/'source').rglob('*'):
        if p.is_file():
            expected[p.relative_to(BASE/'source')] = p.read_bytes()
    rel = Path('src/bfpm_solver.cu')
    original = expected[rel].decode()
    text = original
    op = function(text, '__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(')
    changed = op.replace('double projected_scale = 1.0)',
                         'double projected_scale = 1.0, double extra_S_scale = 1.0)')
    changed = changed.replace('max(S_s[g], 0.0);', 'max(S_s[g], 0.0) * extra_S_scale;')
    changed = changed.replace('max(S_s[g + 1], 0.0);', 'max(S_s[g + 1], 0.0) * extra_S_scale;')
    assert changed != op
    text = text.replace(op, changed, 1)
    # Only propagation matrix assembly receives the extra S factor. Existing
    # dose scoring calls retain default extra_S_scale=1 for a fixed-score test.
    for name in ('factorStrictStreamingEnergyKernel', 'factorCoalescedEnergyKernel'):
        old = function(text, '__global__ void '+name+'(')
        new = old.replace('int n_angle)', 'int n_angle, bool extra_S)')
        assert new.count('t_noflux_boundary, projected_scale);') == 2
        new = new.replace('t_noflux_boundary, projected_scale);',
                          't_noflux_boundary, projected_scale, extra_S ? projected_scale : 1.0);')
        text = text.replace(old, new, 1)
    # All active and fallback launch sites pass the experiment switch.
    import re
    for name in ('factorStrictStreamingEnergyKernel', 'factorCoalescedEnergyKernel'):
        pattern = re.compile(r'('+name+r'<<<.*?>>>\()(.*?)(\);)', re.S)
        def add_switch(m):
            return m[1]+m[2]+', std::getenv("BFPN_DIAGNOSTIC_EXTRA_S") != nullptr'+m[3]
        text, count = pattern.subn(add_switch, text)
        assert count >= 1
    expected[rel] = text.encode()
    rel_angle = Path('src/angle_diffusion.cu')
    original_angle = expected[rel_angle].decode()
    before = 'double2 initial=pairSum(make_double2(rr,rz),sums);\n    double bnorm=blockSum(bb,sums);'
    after = 'double2 initial=pairSum(make_double2(rr,rz),sums);\n    __syncthreads(); // Protect pairSum reads before scratch reuse.\n    double bnorm=blockSum(bb,sums);'
    assert original_angle.count(before) == 1
    expected[rel_angle] = original_angle.replace(before, after).encode()
    if not SOURCE.exists():
        shutil.copytree(BASE/'source', SOURCE)
        for rel, data in expected.items():
            (SOURCE/rel).write_bytes(data)
    for rel, data in expected.items():
        assert (SOURCE/rel).read_bytes() == data, rel
    patch = ''.join(difflib.unified_diff(original.splitlines(True), text.splitlines(True),
                       fromfile='baseline/src/bfpm_solver.cu', tofile='diagnostic/src/bfpm_solver.cu'))
    patch += ''.join(difflib.unified_diff(original_angle.splitlines(True),
                       expected[rel_angle].decode().splitlines(True),
                       fromfile='baseline/src/angle_diffusion.cu', tofile='diagnostic/src/angle_diffusion.cu'))
    (OUT/'source.patch').write_text(patch)
    binary = OUT/'build/bfp_full_metric_solver'
    if not binary.exists():
        with (OUT/'build.log').open('w') as log:
            subprocess.run(['cmake', '-S', str(ROOT), '-B', str(OUT/'build'), f'-DSOURCE={SOURCE}',
                '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc', '-DCMAKE_BUILD_TYPE=Release',
                '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'], stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run(['cmake', '--build', str(OUT/'build'), '--target', 'bfp_full_metric_solver', '-j', '2'],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    return binary


def run(binary, angle, steps=2000, extra=True, noangle=False):
    label = f'angle{angle}' if steps == 2000 else f'validation/n{angle}_{steps}_extra{int(extra)}_noangle{int(noangle)}'
    folder = OUT/label
    folder.mkdir(parents=True, exist_ok=True)
    baseline = BASE/f'angle{angle}/fluka_S'
    base = json.loads((baseline/'run_manifest.json').read_text())
    for p, sha in base['inputs_sha256'].items():
        assert digest(p) == sha
    assert digest(base['stopping_table']) == base['stopping_table_sha256']
    cmd = base['command'].copy()
    cmd[0] = str(binary)
    cmd[1] = str(steps)
    for flag, val in (('--time', steps*.02), ('--lx', steps*.02), ('--output-dir', folder)):
        cmd[cmd.index(flag)+1] = str(val)
    if noangle:
        cmd += ['--no-angle']
    manifest = dict(command=cmd, grid={**base['grid'], 'nx':steps}, binary_sha256=digest(binary),
        source_patch_sha256=digest(OUT/'source.patch'), inputs_sha256=base['inputs_sha256'],
        stopping_table=base['stopping_table'], stopping_table_sha256=base['stopping_table_sha256'],
        baseline_manifest_sha256=digest(baseline/'run_manifest.json'),
        extra_S=extra, pcg_scratch_barrier=True, fixed_baseline_scoring=True,
        scope='Primary and secondary S propagation gets extra sqrt(q); T/loss/source/scoring unchanged.')
    if (folder/'status.json').exists():
        st = json.loads((folder/'status.json').read_text())
        assert st.get('complete') and st.get('valid'), folder
        assert json.loads((folder/'run_manifest.json').read_text()) == manifest
        return folder
    write(folder/'run_manifest.json', manifest)
    start = time.time()
    state = dict(complete=False, valid=False, started_unix=start)
    write(folder/'status.json', state)
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4')
    if extra:
        env['BFPN_DIAGNOSTIC_EXTRA_S'] = '1'
    print('Start', label, flush=True)
    try:
        with (folder/'run.log').open('w') as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            write(folder/'process.json', dict(pid=proc.pid, driver_pid=os.getpid()))
            assert proc.wait() == 0, 'Solver failed'
        d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
        assert len(d) == steps and all(np.isfinite(d[k]).all() for k in d.dtype.names)
        assert max(np.max(abs(d[k])) for k in d.dtype.names[1:]) < 1e6, 'Unphysical blowup'
        np.testing.assert_allclose(d['depth_cm'], np.arange(1,steps+1)*.02, atol=1e-12, rtol=0)
        audits = [dict(v.split('=',1) for v in line.split() if '=' in v)
                  for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
        assert len(audits) == (0 if noangle else 2)
        for a in audits:
            assert float(a['max_true_rel']) < 1e-9
            assert all(int(a[k]) == 0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
        moments = np.loadtxt(folder/'energy_moments.txt').reshape(steps,500,5)
        assert np.isfinite(moments).all()
        if not extra and not noangle:
            ref = np.genfromtxt(baseline/'dose_components_audit.csv', delimiter=',', names=True)[:steps]
            delta = max(float(np.max(abs(d[k]-ref[k]))) for k in d.dtype.names)
            assert delta < 1e-8, delta
            state['baseline_regression_max_abs'] = delta
        state.update(complete=True, valid=True, pcg_audits=audits,
            outputs_sha256={p.name:digest(p) for p in (folder/'dose_components_audit.csv',folder/'energy_moments.txt')})
    except BaseException as exc:
        state.update(error=repr(exc))
        raise
    finally:
        state.update(seconds=time.time()-start)
        write(folder/'status.json', state)
    print('Finish', label, state['seconds'], flush=True)
    return folder


def main():
    binary = prepare()
    # Exercise the actual active kernel with S enabled/disabled. The zero-angle
    # primary has sqrt(q)=1 and must be identical in the paired no-angle control.
    for n in (11,21):
        run(binary,n,10,False)
    a,b = [run(binary,11,10,extra,True) for extra in (False,True)]
    da,db = [np.genfromtxt(p/'dose_components_audit.csv',delimiter=',',names=True) for p in (a,b)]
    identity = max(float(np.max(abs(da[k]-db[k]))) for k in ('primary_material','primary_continuous'))
    assert identity < 1e-10
    write(OUT/'validation.json',dict(axis_primary_identity_max_abs=identity, regression_angles=[11,21]))
    for n in (11,21):
        run(binary,n)
    subprocess.run([str(ROOT/'venv/bin/python'), str(ROOT/'analyze_water230_S_inv_mu_test.py')], check=True)
    write(OUT/'status.json',dict(complete=True, valid=True, angles=[11,21]))


if __name__ == '__main__':
    main()
