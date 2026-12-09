"""Independent accuracy gates for the cached nonuniform full-metric PCG source."""
import json
import os
from pathlib import Path
import subprocess
import shutil

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh, spsolve

from verify_angle_nonuniform import geometry
from verify_angle_resolution_kernel import HARNESS
from run_low_energy_stopping_audit import ROOT, digest, write

OUT = ROOT / 'water230_nonuniform_primary_verified'
ORIGINAL_SOURCE = ROOT / 'water230_nonuniform_full_angle41/source'
SOURCE = OUT / 'source'


def prepare():
    """Add primary-only scoring output, leaving all evolution kernels unchanged."""
    OUT.mkdir(exist_ok=True)
    if not SOURCE.exists():
        shutil.copytree(ORIGINAL_SOURCE, SOURCE)
        p = SOURCE/'src/bfpm_solver.cu'
        s = p.read_text()
        anchor = '''        if (include_secondary && !phys.primary_only && !phys.energy_only) {
            const double secondary_no_loss = strict_idd('''
        assert s.count(anchor) == 1
        diagnostic = '''        if (phys.primary_only && !include_secondary) {
            static int primary_audit_step=0;
            static std::ofstream primary_audit("dose_components_audit.csv");
            if(primary_audit_step==0)primary_audit<<"depth_cm,primary_material,primary_continuous,primary_stopping,secondary_material,source_energy,last_primary,last_total\\n";
            const double pc=strict_idd(d_F.data(),d_f_F.data(),d_primary_S_s.data(),d_primary_sigma_c.data(),d_primary_T_c.data(),false,false,nullptr,false);
            const bool saved_omit=phys.strict_dose_omit_t;
            phys.strict_dose_omit_t=true;
            const double ps=strict_idd(d_F.data(),d_f_F.data(),d_primary_S_s.data(),d_primary_sigma_c.data(),d_primary_T_c.data(),false,false,nullptr,false);
            phys.strict_dose_omit_t=saved_omit;
            primary_audit<<std::setprecision(17)<<(++primary_audit_step)*grid.dt<<','<<value<<','<<pc<<','<<ps<<",0,0,"<<value<<','<<value<<'\\n';
        }
'''
        p.write_text(s.replace(anchor, diagnostic+anchor))
        diff = subprocess.run(['diff', '-u', str(ORIGINAL_SOURCE/'src/bfpm_solver.cu'), str(p)],
                              capture_output=True, text=True)
        assert diff.returncode == 1
        (OUT/'primary_scoring_only.patch').write_text(diff.stdout)
    with (OUT/'build.log').open('w') as log:
        subprocess.run(['cmake', '-S', str(ROOT), '-B', str(OUT/'build'), f'-DSOURCE={SOURCE}',
                        '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc', '-DCMAKE_BUILD_TYPE=Release'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run(['cmake', '--build', str(OUT/'build'), '--target', 'bfp_full_metric_solver', '-j2'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def manufactured(n, alpha):
    """Solve -div(G grad chi)+q^-2 chi=f, chi=(1-u²)(1-v²), zero boundaries.

    Stiffness uses production 2x2 quadrature, load and error use independent
    5x5 quadrature. Error integrates the actual piecewise Q1 function.
    """
    nodes, area, q, D = geometry(n, alpha)
    z, w = np.polynomial.legendre.leggauss(5)
    xi, eta = np.meshgrid(z, z)
    qw = np.outer(w, w)
    signs = ((-1, -1), (1, -1), (-1, 1), (1, 1))
    basis = np.array([(1+sx*xi)*(1+sy*eta)/4 for sx, sy in signs])
    rhs = np.zeros(n*n)
    cells = []
    for j in range(n+1):
        for i in range(n+1):
            dx, dy = nodes[i+1]-nodes[i], nodes[j+1]-nodes[j]
            u = nodes[i]+(1+xi)*dx/2
            v = nodes[j]+(1+eta)*dy/2
            Q = 1+u*u+v*v
            gx, gy = -2*u*(1-v*v), -2*v*(1-u*u)
            hxx, hyy, hxy = -2*(1-v*v), -2*(1-u*u), 4*u*v
            force = -(2*(u*gx+v*gy)+(1+u*u)*hxx+2*u*v*hxy+(1+v*v)*hyy)/np.sqrt(Q)
            force += (1-u*u)*(1-v*v)/(Q*Q)
            ids = [(j+dj-1)*n+i+di-1 if 1 <= j+dj <= n and 1 <= i+di <= n else None
                   for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1))]
            measure = qw*dx*dy/4
            for b, index in zip(basis, ids):
                if index is not None:
                    rhs[index] += np.sum(measure*force*b)
            cells.append((ids, measure, (1-u*u)*(1-v*v)))
    operator = -D+diags(area/q**2)
    chi = spsolve(operator, rhs)
    error = exact_norm = 0.
    for ids, measure, exact in cells:
        approximate = sum(b*(0 if k is None else chi[k]) for b, k in zip(basis, ids))
        error += np.sum(measure*(approximate-exact)**2)
        exact_norm += np.sum(measure*exact**2)
    residual = np.linalg.norm(operator@chi-rhs)/np.linalg.norm(rhs)
    assert residual < 1e-10
    return {'n': n, 'alpha': alpha, 'relative_L2_error': float(np.sqrt(error/exact_norm)),
            'direct_residual': float(residual)}


def gpu_check(n, alpha):
    folder = OUT / f'verification/n{n}_alpha{alpha:g}'
    folder.mkdir(parents=True, exist_ok=True)
    harness = HARNESS.replace('#include "source/src/angle_diffusion.cu"',
                             f'#include "{SOURCE}/src/angle_diffusion.cu"')
    harness = harness.replace('const int n=61,', f'const int n={n},')
    # Probe the device cache and the exact weights used by energy/dose kernels.
    probe = '''
__global__ void probeGeometry(double* out,int m){
 int a=blockIdx.x*blockDim.x+threadIdx.x;if(a>=m)return;
 out[3*a]=projectedQ(a);out[3*a+1]=projectedSqrtQ(a);
 out[3*a+2]=projectedQMinusThreeHalves(a);
}
'''
    harness = harness.replace('int main(){', probe+'\nint main(){')
    harness = harness.replace(' ck(cudaFree(state));', '''
 double* geom;ck(cudaMalloc(&geom,3*m*sizeof(double)));
 probeGeometry<<<(m+255)/256,256>>>(geom,m);ck(cudaDeviceSynchronize());
 std::vector<double> geometry(3*m);ck(cudaMemcpy(geometry.data(),geom,3*m*8,cudaMemcpyDeviceToHost));
 save("device_geometry.bin",geometry);ck(cudaFree(geom));
 ck(cudaFree(state));''')
    # Use a smooth function of physical coordinates, not uniform-grid indices.
    harness = harness.replace('double u=-1.+(a%n+1)*h,v=-1.+(a/n+1)*h;',
                              'double u=angleMeshNode(a%n+1,n,h),v=angleMeshNode(a/n+1,n,h);')
    (folder / 'verify.cu').write_text(harness)
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    env['BFPN_ANGLE_MESH_ALPHA'] = str(alpha)
    include = ROOT / 'venv/lib/python3.12/site-packages/nvidia/cublas/include'
    with (folder / 'build.log').open('w') as log:
        subprocess.run(['/usr/local/cuda/bin/nvcc', '-O2', '-std=c++17', '-arch=sm_120',
                        f'-I{include}', str(folder / 'verify.cu'), '-o', str(folder / 'verify')],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    with (folder / 'run.log').open('w') as log:
        subprocess.run([str(folder / 'verify')], cwd=folder, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    nodes, area, q, D = geometry(n, alpha)
    m, h = n*n, 2/(n+1)
    w = np.fromfile(folder / 'weight.bin')
    sq = np.fromfile(folder / 'sqrtq.bin')
    stencil = np.fromfile(folder / 'stencil.bin').reshape(m, 9)
    np.testing.assert_allclose(w, area/(h*h*q*q), rtol=3e-14, atol=1e-14)
    np.testing.assert_allclose(sq, np.sqrt(q), rtol=3e-15)
    device = np.fromfile(folder / 'device_geometry.bin').reshape(m, 3)
    expected_device = np.column_stack((q, np.sqrt(q), area/(h*h*q**1.5)))
    np.testing.assert_allclose(device, expected_device, rtol=4e-14, atol=1e-14)
    expected = np.zeros_like(stencil)
    for a in range(m):
        j, i = divmod(a, n)
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                if 0 <= j+dj < n and 0 <= i+di < n:
                    expected[a, (dj+1)*3+di+1] = D[a, a+dj*n+di]/h**2
    np.testing.assert_allclose(stencil, expected, rtol=2e-11, atol=2e-11)
    assert np.max(abs((D-D.T).data), initial=0) < 1e-13
    minimum = float(eigsh(-D, k=1, which='SA', return_eigenvectors=False)[0])
    assert minimum > 0
    old = np.fromfile(folder / 'input.bin').reshape(5, 3, m)
    new = np.fromfile(folder / 'output.bin').reshape(5, 3, m)
    per = []
    for g, s in enumerate(np.fromfile(folder / 'sigma.bin')):
        M = diags(area/q**2)
        A, B = M-.005*s*D, M+.005*s*D
        rhs = B@(old[g]*sq).T
        ref, actual = spsolve(A, rhs), (new[g]*sq).T
        # Check every input independently, so delta cannot hide Gaussian errors.
        errors = np.linalg.norm(actual-ref, axis=0)/np.linalg.norm(ref, axis=0)
        residuals = np.linalg.norm(A@actual-rhs, axis=0)/np.linalg.norm(rhs, axis=0)
        assert errors.max() < 1e-8 and residuals.max() < 1e-9
        per.append({'sigma': float(s), 'relative_errors': errors.tolist(),
                    'true_relative_residuals': residuals.tolist()})
    return {'n': n, 'alpha': alpha, 'stiffness_min_eigenvalue': minimum,
            'stencil_max_absolute_difference': float(abs(stencil-expected).max()), 'solves': per}


def main():
    prepare()
    checks = []
    for n, alpha in ((11, 0.), (41, 3.), (61, 3.)):
        print(f'Independent GPU/CPU verification n={n}, alpha={alpha}', flush=True)
        checks.append(gpu_check(n, alpha))
    errors = []
    for n in (11, 21, 41, 61):
        result = manufactured(n, 3.)
        if errors:
            rate = np.log(errors[-1]['relative_L2_error']/result['relative_L2_error']) / np.log((n+1)/(errors[-1]['n']+1))
            result['observed_L2_order'] = float(rate)
            assert rate > 1.7, result
        errors.append(result)
        print(result, flush=True)
    write(OUT / 'verification.json', {'complete': True, 'gpu_cpu': checks,
          'manufactured': errors,
          'source_sha256': {str(p.relative_to(SOURCE)): digest(p) for p in SOURCE.rglob('*') if p.is_file()},
          'binary_sha256': digest(OUT/'build/bfp_full_metric_solver'),
          'mass_definition': 'Positive nodal dual-cell area times q^-2; a quadrature lumping, not exact full consistent Q1 mass.',
          'limits': 'Finite-domain Dirichlet problem; no unconditional positivity or exact discrete J-mass conservation claim.'})


if __name__ == '__main__':
    main()
