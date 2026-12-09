"""Audit the water230 stopping operator and original CUDA score on 11x11 angles.

Extracts production functions verbatim; independent references use Gauss
integration of S_h*psi_h and the numerical endpoint flux. No transport run or
baseline files are changed. Run with verification/figure9/venv/bin/python.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / 'eq112_113_weak_reference_secondary/water230_pcg_psi_order/source/src'


def function(text, signature):
    start = text.index(signature)
    brace = text.index('{', start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


HARNESS = r'''
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "projected_weights.cuh"
namespace Numerics { constexpr double EPSILON=1e-30; }
struct EnergyVec2 { double x,y; };
__device__ double projectedQDevice(int angle) {
    return projectedQ(angle,11,11,2./12,2./12);
}
#define CHECK(x) do { auto err=(x); if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err)); } while(0)
OPERATOR
KERNEL
template<class T> T* device(const std::vector<T>& a) {
    T* p; CHECK(cudaMalloc(&p,a.size()*sizeof(T)));
    CHECK(cudaMemcpy(p,a.data(),a.size()*sizeof(T),cudaMemcpyHostToDevice)); return p;
}
int main(int argc,char**argv) {
    const int n=500,na=121,ny=2,nz=2,lanes=9*na;
    const double h=259./n,emin=1.,rho=1.37,du=2./12,dv=du,dy=.3,dz=.4;
    std::vector<double>S(n+1),sigma(n,0.),T(2*n+1,0.),en(n+1),ones(n,1.);
    std::ifstream in(argv[1],std::ios::binary); in.read((char*)S.data(),S.size()*sizeof(double));
    if(!in)throw std::runtime_error("Cannot read stopping faces");
    for(int g=0;g<=n;++g)en[g]=emin+g*h;
    auto ds=device(S),dsig=device(sigma),dt=device(T),de=device(en),dones=device(ones);
    const int total=n*lanes,blocks=(total+511)/512;
    std::vector<double>parts(blocks); auto dp=device(parts);
    std::cout << "case,local_weak_scaled_error,gpu_moment,independent_volume,independent_cutoff,global_scaled_error\n";
    for(int test=0;test<4;++test){
        std::vector<double>F(total),f(total);
        long double volume=0,cutoff=0,weak_error=0;
        for(int lane=0;lane<lanes;++lane){
            int a=lane%na,sp=lane/na,iy=sp%3,iz=sp/3;
            double q=projectedQ(a,11,11,du,dv),scale=std::sqrt(q);
            double weight=(iy==0||iy==2?.5:1.)*(iz==0||iz==2?.5:1.)*du*dv*dy*dz/(q*std::sqrt(q));
            for(int g=0;g<n;++g){
                double E=emin+(g+.5)*h;
                double amp=test==0?std::exp(-std::pow((E-2.)/1.5,2)):
                           test==1?std::exp(-std::pow((E-100.)/12.,2)):
                           test==2?1.:std::pow(10.,-10.*((lane+g)%7));
                double v=amp*(test>=2?std::sin(1.31*g+.27*lane):1.+.2*std::cos(.27*lane));
                double slope=amp*(test>=2?.8*std::cos(.87*g+.13*lane):.15*std::sin(.5*g+.13*lane));
                F[g*lanes+lane]=v; f[g*lanes+lane]=slope;
                // Independent two-point Gauss integral, exact for S_h*psi_h.
                const long double z=1.L/std::sqrt(3.L);
                long double cell=0;
                for(long double xi:{-z,z}){
                    long double sv=((1-xi)*S[g]+(1+xi)*S[g+1])/2;
                    cell+=h/2*sv*(v+slope*xi);
                }
                volume+=weight*scale*cell;
                if(g==0)cutoff+=weight*scale*emin*S[0]*(v-slope);
            }
            for(int g=0;g<n;++g){
                auto state=[&](int j)->EnergyVec2{
                    return j<0||j>=n?EnergyVec2{0,0}:EnergyVec2{F[j*lanes+lane],f[j*lanes+lane]};};
                auto lo=state(g-1),cur=state(g),hi=state(g+1);
                auto op=applyStrictEnergyOperator(g,n,lo,cur,hi,S.data(),sigma.data(),T.data(),h,rho,true,false,false,false,scale);
                long double cell=0,z=1.L/std::sqrt(3.L);
                for(long double xi:{-z,z})
                    cell+=h/2*((1-xi)*S[g]+(1+xi)*S[g+1])/2*(cur.x+cur.y*xi);
                long double left=S[g]*(cur.x-cur.y),right=S[g+1]*(hi.x-hi.y);
                long double expected0=rho*scale*(right-left)/h;
                long double expected1=3*rho*scale/h*(right+left-2*cell/h);
                weak_error=std::max(weak_error,std::abs(op.x-expected0)/(1+std::abs(expected0)));
                weak_error=std::max(weak_error,std::abs(op.y-expected1)/(1+std::abs(expected1)));
            }
        }
        auto df=device(F),df2=device(f);
        strictEnergyDepositionLaneKernel<<<blocks,256,256*sizeof(double)>>>(
            df,df2,nullptr,nullptr,nullptr,nullptr,ds,dsig,dt,de,dp,n,lanes,0,9,na,ny,nz,
            h,rho,du*dv*dy*dz,true,false,false,false,false,true,false,false,false,dones,nullptr,total);
        CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(parts.data(),dp,parts.size()*sizeof(double),cudaMemcpyDeviceToHost));
        long double score=0;for(double p:parts)score+=p;
        long double error=std::abs(score-volume-cutoff)/(1+std::abs(volume+cutoff));
        std::cout<<test<<","<<std::setprecision(17)<<(double)weak_error<<","<<(double)score<<","<<(double)volume<<","<<(double)cutoff<<","<<(double)error<<"\n";
        if(weak_error>1e-10||error>1e-10)return 2;
        CHECK(cudaFree(df));CHECK(cudaFree(df2));
    }
    CHECK(cudaFree(ds));CHECK(cudaFree(dsig));CHECK(cudaFree(dt));CHECK(cudaFree(de));CHECK(cudaFree(dones));CHECK(cudaFree(dp));
}
'''


def interpolation_audit(table, output):
    """Compare S_h with the supplied fine table for fixed smooth test fluences.

    Split quadrature at every fine-table knot, so the fine-table integral of
    S(E) times the linear test fluence in each coarse cell is exact.
    """
    x, s = table[:, 0], table[:, 1]
    rows = []
    for ng in (500, 1000, 2000):
        edges = np.linspace(1., 260., ng+1)
        faces = np.interp(edges, x, s)
        h = edges[1]-edges[0]
        mid = (edges[:-1]+edges[1:])/2
        z, w = np.polynomial.legendre.leggauss(2)
        for center, width in ((2., 1.5), (5., 2.), (100., 12.), (230., 2.)):
            # Exact cell L2 projection of a fixed analytic fluence, using GL16.
            q, qw = np.polynomial.legendre.leggauss(16)
            v = np.exp(-((mid[:, None]+h/2*q-center)/width)**2)
            F = (v*qw).sum(axis=1)/2
            f = 3*(v*qw*q).sum(axis=1)/2
            approx = h*np.sum((faces[:-1]+faces[1:])/2*F + (faces[1:]-faces[:-1])/6*f)
            fine = 0.
            for g, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                knots = np.r_[lo, x[(x>lo)&(x<hi)], hi]
                E = (knots[:-1, None]+knots[1:, None])/2 + np.diff(knots)[:, None]/2*z
                psi = F[g]+f[g]*2*(E-mid[g])/h
                fine += np.sum(np.diff(knots)/2*(np.interp(E,x,s)*psi*w).sum(axis=1))
            rows.append((ng, center, width, approx, fine, (approx-fine)/fine))
    np.savetxt(output/'fixed_fluence_interpolation.csv', rows, delimiter=',',
               header='ng,center_MeV,width_MeV,linear_S_volume,fine_table_volume,relative_difference', comments='')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=ROOT/'stopping_derivative_audit_water230_angle11')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = args.source.resolve()
    text = (source/'bfpm_solver.cu').read_text()
    op = function(text, '__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(')
    kernel = function(text, '__global__ void strictEnergyDepositionLaneKernel(')
    host_op = op.replace('__device__ __forceinline__', '__host__ __device__ __forceinline__', 1)
    harness = HARNESS.replace('\nOPERATOR\n', '\n'+host_op+'\n').replace('\nKERNEL\n', '\n'+kernel+'\n')
    cu = output/'extracted_stopping_audit.cu'
    cu.write_text(harness)
    table_path = ROOT/'fluka_unrestricted_stopping/water/paper_water_230_stopping001_PWATER_GETLET.csv'
    table = np.loadtxt(table_path, delimiter=',', skiprows=1)
    faces_path = ROOT/'eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle11/fluka_S/stopping_faces_audit.csv'
    faces = np.loadtxt(faces_path, delimiter=',', skiprows=1)
    np.testing.assert_allclose(faces[:, 0], np.linspace(1.,260.,501), rtol=0, atol=1e-12)
    np.testing.assert_allclose(faces[:, 1], np.interp(faces[:, 0],table[:, 0],table[:, 1]), rtol=1e-12)
    np.testing.assert_array_equal(faces[:, 1], faces[:, 2])
    faces[:, 1].astype('float64').tofile(output/'stopping_faces.bin')
    command = ['/usr/local/cuda/bin/nvcc','-O2','-std=c++17','-arch=sm_120',f'-I{source}',str(cu),'-o',str(output/'audit')]
    compiled = subprocess.run(command, capture_output=True, text=True)
    (output/'compile.log').write_text(compiled.stdout+compiled.stderr)
    compiled.check_returncode()
    run = subprocess.run([str(output/'audit'),str(output/'stopping_faces.bin')], capture_output=True, text=True)
    (output/'gpu_identity.csv').write_text(run.stdout)
    (output/'run.log').write_text(run.stderr)
    run.check_returncode()
    gpu = np.genfromtxt(output/'gpu_identity.csv',delimiter=',',names=True)
    # Show that the independent checks detect the specific mistakes at issue.
    controls = {}
    for name, old, new in (
        ('wrong_S_slope_sign', '- density * (S_hi - S_lo) * inv_h * cur.y',
         '+ density * (S_hi - S_lo) * inv_h * cur.y'),
        ('wrong_energy_moment_weight', '+ dose_op.y * dg * dg / 6.0',
         '+ dose_op.y * dg * dg / 3.0'),
    ):
        assert harness.count(old) == 1
        mutated = output/f'negative_control_{name}.cu'
        mutated.write_text(harness.replace(old, new))
        executable = output/f'negative_control_{name}'
        build = subprocess.run(command[:-3]+[str(mutated),'-o',str(executable)], capture_output=True,text=True)
        (output/f'{name}_compile.log').write_text(build.stdout+build.stderr)
        build.check_returncode()
        result = subprocess.run([str(executable),str(output/'stopping_faces.bin')],capture_output=True,text=True)
        (output/f'{name}.csv').write_text(result.stdout)
        assert result.returncode == 2, f'Negative control was not detected: {name}'
        controls[name] = {'detected': True, 'exit_code': result.returncode}
    archived_source = ROOT/'eq112_113_weak_reference_secondary/pcg_galerkin_bone_water230_moments/reproducibility/pcg/source/src/bfpm_solver.cu'
    archived = archived_source.read_text()
    equivalent = (
        function(archived, '__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(') == op
        and function(archived, '__global__ void strictEnergyDepositionLaneKernel(') == kernel)
    assert equivalent, 'Archived PCG operator/score differs from tested source'
    interpolation = interpolation_audit(table, output)
    first_mid = (faces[0,0]+faces[1,0])/2
    summary = {
        'complete': True, 'angular_grid': [11,11], 'energy_groups_gpu': 500,
        'energy_interval_MeV': [1,260], 'density_test_g_per_cm3': 1.37,
        'source': str(source), 'source_sha256': hashlib.sha256((source/'bfpm_solver.cu').read_bytes()).hexdigest(),
        'operator_sha256': hashlib.sha256(op.encode()).hexdigest(),
        'score_kernel_sha256': hashlib.sha256(kernel.encode()).hexdigest(),
        'table_sha256': hashlib.sha256(table_path.read_bytes()).hexdigest(),
        'faces_sha256': hashlib.sha256(faces_path.read_bytes()).hexdigest(),
        'compile_command': command,
        'archived_PCG_operator_and_score_identical': equivalent,
        'negative_controls': controls,
        'max_local_weak_scaled_error': float(max(gpu['local_weak_scaled_error'])),
        'max_gpu_score_scaled_error': float(max(gpu['global_scaled_error'])),
        'first_group_midpoint_S_relative_difference': float((faces[0,1]+faces[1,1])/2/np.interp(first_mid,table[:,0],table[:,1])-1),
        'fixed_fluence_cases': len(interpolation),
        'scope': 'Original production stopping operator and CUDA score, manufactured P1 states; T/loss/source off. Independent Gauss weak residual and volume+numerical-cutoff reference.',
        'limitations': 'Not a full transported-psi dose audit, energy/depth convergence study, or proof of agreement with FLUKA. Fine stopping table is a coefficient reference, not exact physical S.',
    }
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines = ['# Water230 stopping derivative audit: 11x11 angles', '',
        'Only the stopping term is active. The source operator and original CUDA dose kernel are extracted, not reimplemented.', '',
        'Reference 1: per-cell DG coefficients from independent two-point Gauss weak integration.',
        'Reference 2: the complete GPU score equals the Gauss integral of S_h psi_h plus the lower-energy numerical-flux energy; upper inflow is zero.',
        'The test includes every angular node, trapezoidal transverse boundaries, non-unit density, signed states, low-energy support and large dynamic range.', '',
        f"Maximum local weak scaled error: {summary['max_local_weak_scaled_error']:.6g}.",
        f"Maximum GPU score scaled error: {summary['max_gpu_score_scaled_error']:.6g}.",
        'Scaled error is abs(actual-reference)/(1+abs(reference)); tolerance is 1e-10.', '',
        'Both extracted functions are byte-identical to the archived reproducibility PCG source.',
        'Negative controls passed: reversing the S-slope sign and replacing the modal energy-moment weight 1/6 by 1/3 are both rejected.', '',
        '## Fixed-fluence coefficient interpolation', '',
        'For each grid the same analytic Gaussian is projected onto P1. Compare S_h against the fine input table on that same projected state. This isolates coefficient interpolation, not transport or full dose error.', '',
        '| Groups | Gaussian center (MeV) | Width (MeV) | Volume difference (%) |',
        '|---:|---:|---:|---:|']
    lines += [f'| {n} | {c:g} | {w:g} | {100*e:.6f} |' for n,c,w,a,b,e in interpolation]
    lines += ['', '## Conclusion and limits', '',
        'No stopping-derivative sign, flux, modal-weight or global-score inconsistency was found in these checks. The first-group midpoint S_h differs from the fine table by '+f"{100*summary['first_group_midpoint_S_relative_difference']:.4f}%.",
        'This coefficient error is distinct from an incorrect S derivative. Full transported-state and energy/depth convergence remain untested here.', '',
        'Reproduce from repository root:', '',
        '```bash', 'verification/figure9/venv/bin/python verification/figure9/verify_stopping_derivative.py', '```', '']
    (output/'README.md').write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
