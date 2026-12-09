"""Separate angular algebra, spatial stencil, metric and off-axis energy coupling.

All changes live in angle_solver_bridge/source. Original T only. Diagnostic
hybrids are controlled equations, not proposed physical corrections.
"""
import argparse
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from run_low_energy_stopping_audit import ROOT, digest, write

OUT = ROOT / 'angle_solver_bridge'
MECHANISM = ROOT / 'water230_angle_peak_mechanism'
OLD = ROOT.parents[2] / 'BFPn_GPU'


def prepare():
    OUT.mkdir(exist_ok=True)
    source = OUT / 'source'
    if not source.exists():
        shutil.copytree(MECHANISM / 'source', source)
    # Always derive deterministically from the locked diagnostic source.
    angle_path = MECHANISM / 'source/src/angle_diffusion.cu'
    original = angle_path.read_text()
    angle = original
    anchor = '    const int n_angle = nmu * nom;\n'
    start = angle.index('FullMetricAngularGeometry assembleFullMetricAngularGeometry(')
    pos = angle.index(anchor, start)
    insert = '''    const char* bridge_env = std::getenv("BFPN_BRIDGE_ANGLE");
    const std::string bridge_mode = bridge_env ? bridge_env : "full";
    if (bridge_mode != "full" && bridge_mode != "flat_q1" && bridge_mode != "flat_fd")
        throw std::invalid_argument("unknown bridge angle mode");
    const bool bridge_flat = bridge_mode != "full";
'''
    angle = angle[:pos] + insert + angle[pos:]
    angle = angle.replace('geometry.sqrt_q[j * nom + i] = std::sqrt(q);',
                          'geometry.sqrt_q[j * nom + i] = bridge_flat ? 1.0 : std::sqrt(q);')
    angle = angle.replace('geometry.weight[j * nom + i] = 1.0 / (q * q);',
                          'geometry.weight[j * nom + i] = bridge_flat ? 1.0 : 1.0 / (q * q);')
    for expr in ['(1.0 + u * u) * inv_sqrt_q', 'u * v * inv_sqrt_q', '(1.0 + v * v) * inv_sqrt_q']:
        assert angle.count('= ' + expr + ';') == 1
        angle = angle.replace('= ' + expr + ';', '= bridge_flat ? ' + ('0.0' if expr.startswith('u * v') else '1.0') + ' : ' + expr + ';')
    start = angle.index('FullMetricAngularGeometry assembleFullMetricAngularGeometry(')
    end = angle.index('    return geometry;', start)
    angle = angle[:end] + '''    if (bridge_mode == "flat_fd") {
        // Exact same five-point Dirichlet Laplacian diagonalized by old DST.
        std::fill(geometry.dg_stencil.begin(), geometry.dg_stencil.end(), 0.0);
        for (int j=0;j<nmu;++j) for (int i=0;i<nom;++i) {
            double* s=geometry.dg_stencil.data()+9*(j*nom+i);
            s[4]=-2.0/(du*du)-2.0/(dv*dv);
            if (i>0) s[3]=1.0/(du*du);
            if (i+1<nom) s[5]=1.0/(du*du);
            if (j>0) s[1]=1.0/(dv*dv);
            if (j+1<nmu) s[7]=1.0/(dv*dv);
        }
    }
''' + angle[end:]
    if (source / 'src/angle_diffusion.cu').read_text() != angle:
        (source / 'src/angle_diffusion.cu').write_text(angle)
    # Existing capture records physical J plus angular moments. Add raw
    # coordinate-integral coefficients for comparison with flat-angle hybrids.
    original_bfp = (MECHANISM / 'source/src/bfpm_solver.cu').read_text()
    bfp = original_bfp
    a = bfp.index('__global__ void angleAuditMoments(')
    b = bfp.index('\n__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(', a)
    capture = bfp[a:b]
    capture = capture.replace('double v[8]={};', 'double v[10]={};')
    capture = capture.replace('double weights[4]={w,w*sqrt(q),w*r2,w*r2*r2};',
                              'double weights[5]={w,w*sqrt(q),w*r2,w*r2*r2,w*q*sqrt(q)};')
    capture = capture.replace('j<4;', 'j<5;').replace('8*256', '10*256').replace('j<8;', 'j<10;')
    capture = capture.replace('out[8*g+j]', 'out[10*g+j]').replace('ng*8', 'ng*10')
    assert 'j<8' not in capture and '8*g' not in capture
    bfp = bfp[:a] + capture + bfp[b:]
    if (source / 'src/bfpm_solver.cu').read_text() != bfp:
        (source / 'src/bfpm_solver.cu').write_text(bfp)
    for name, before, after in [('angle_diffusion.cu', original, angle), ('bfpm_solver.cu', original_bfp, bfp)]:
        (OUT / (name + '.patch')).write_text(''.join(difflib.unified_diff(
            before.splitlines(True), after.splitlines(True), fromfile='mechanism/'+name, tofile='bridge/'+name)))
    binary = OUT / 'build/bfp_full_metric_solver'
    with (OUT / 'build.log').open('w') as f:
        subprocess.run(['cmake', '-S', str(ROOT), '-B', str(OUT/'build'), f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc', '-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'], stdout=f, stderr=subprocess.STDOUT, check=True)
        subprocess.run(['cmake', '--build', str(OUT/'build'), '--target', 'bfp_full_metric_solver', '-j', '2'],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    return binary


def run(binary, label, mode='full', flat_energy=False, old=False, noangle=False, steps=2000, n=41):
    folder = OUT / label
    folder.mkdir(exist_ok=True)
    base = json.loads((MECHANISM/'n41_full/run_manifest.json').read_text())
    cmd = base['command'].copy()
    cmd[0] = str(OLD/'build/bin/bfp_solver') if old else str(binary)
    cmd[1] = str(steps)
    for flag, value in [('--nmu', n), ('--nom', n), ('--time', steps*.02), ('--lx', steps*.02), ('--output-dir', folder)]:
        cmd[cmd.index(flag)+1] = str(value)
    if old and '--projected-source-weak-form' in cmd:
        cmd.remove('--projected-source-weak-form')
    cmd += ['--save-energy-moments']
    if noangle:
        cmd += ['--no-angle']
    assert '--primary-straggling-scale-table' not in cmd, 'Original T only'
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env['OPENBLAS_NUM_THREADS'] = '1'
    if not old:
        env['BFPN_BRIDGE_ANGLE'] = mode
        if flat_energy:
            env['BFPN_ANGLE_AUDIT_FLAT_ENERGY'] = '1'
    inputs = {str(p):digest(p) for p in Path(cmd[cmd.index('--data')+1]).glob('*.txt')}
    inputs[cmd[cmd.index('--stopping-table')+1]] = digest(cmd[cmd.index('--stopping-table')+1])
    manifest = dict(command=cmd, inputs_sha256=inputs, binary_sha256=digest(cmd[0]),
        environment={k:v for k,v in env.items() if k.startswith('BFPN_')},
        old=old, angle_mode='old_fd_dst' if old else mode, flat_energy=True if old else flat_energy,
        noangle=noangle, steps=steps, n=n, T='original', scope='Water230 primary-only no transverse',
        capture_columns=['J_psi1','J_psi2','qinv_psi1','qinv_psi2','J_r2_psi1','J_r2_psi2',
                         'J_r4_psi1','J_r4_psi2','coordinate_psi1','coordinate_psi2'])
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        assert json.loads((folder/'run_manifest.json').read_text()) == manifest
        return
    assert not (folder/'energy_moments.txt').exists(), 'Use a new label for incomplete output'
    write(folder/'run_manifest.json', manifest)
    write(folder/'status.json', dict(complete=False))
    print('Start', label, flush=True)
    start=time.monotonic()
    with (folder/'run.log').open('w') as f:
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    moments=np.loadtxt(folder/'energy_moments.txt').reshape(steps,500,5)
    assert np.isfinite(moments).all()
    np.testing.assert_allclose(moments[:,0,1],np.arange(1,steps+1)*.02,atol=1e-9,rtol=0)
    if not old:
        for name in ['primary','before_angle','after_angle']:
            v=np.fromfile(folder/(name+'_moments.bin')).reshape(steps,500,10)
            assert np.isfinite(v).all()
        final=np.fromfile(folder/'primary_moments.bin').reshape(steps,500,10)
        # energy_moments uses six-significant-digit legacy text output.
        np.testing.assert_allclose(final[:,:,8:10],moments[:,:,3:5],atol=1e-26,rtol=5.1e-6)
    audits=[dict(t.split('=',1) for t in line.split() if '=' in t) for line in
            (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    for audit in audits:
        assert float(audit['max_true_rel']) < 1e-9
        assert all(int(audit[k])==0 for k in ['over_1e-9','significant_breakdown','significant_maxiter'])
    write(folder/'status.json', dict(complete=True, seconds=time.monotonic()-start, pcg_audits=audits,
        outputs_sha256={p.name:digest(p) for p in folder.iterdir() if p.suffix=='.bin' or p.name=='energy_moments.txt'}))
    print('Finish',label,'seconds',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    binary=prepare()
    if args.smoke:
        run(binary,'smoke_full',steps=10)
        run(binary,'smoke_fd_flat',mode='flat_fd',flat_energy=True,steps=10)
        run(binary,'smoke_old',old=True,steps=10)
    else:
        run(binary,'old_dst',old=True)
        for mode in ['flat_fd','flat_q1','full']:
            for flat in [True,False]:
                run(binary,mode+('_flat_energy' if flat else '_full_energy'),mode=mode,flat_energy=flat)
        run(binary,'new_noangle',noangle=True)
        run(binary,'old_noangle',old=True,noangle=True)
        write(OUT/'status.json',dict(complete=True,full_runs=9,T='original'))
