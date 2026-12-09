"""Build an isolated, exact-zero source shortcut for this no-angle experiment.

The primary is identically zero away from its central angular node. Retain
the original CSR weight and arithmetic for that one contributing input.
This does not change secondary angular support, transport, or dose scoring.
"""
import difflib
import shutil
import subprocess

from run_dose_formula_matrix import OUT as TEMPLATE
from run_low_energy_stopping_audit import ROOT, digest, write

OUT = ROOT / 'noangle_grid_dose'


def prepare():
    source = OUT / 'axis_source'
    if not source.exists():
        shutil.copytree(TEMPLATE / 'source', source)
    original = (TEMPLATE / 'source/src/projected_source.cuh').read_text()
    old = '''    for(int p=ptr[col];p<ptr[col+1];++p){
        const int src_lane=base+in_idx[p];'''
    new = '''    // Diagnostic build: the caller rejects every non-axial-primary setup.
    // Incoming CSR indices are sorted; every other primary input is exactly 0.
    const int center=nangle/2;
    int lo=ptr[col],hi=ptr[col+1];
    while(lo<hi){const int mid=lo+(hi-lo)/2;
        if(in_idx[mid]<center)lo=mid+1;else hi=mid;}
    const int stop=(lo<ptr[col+1] && in_idx[lo]==center)?lo+1:lo;
    for(int p=lo;p<stop;++p){
        const int src_lane=base+in_idx[p];'''
    assert original.count(old) == 1
    modified = original.replace(old, new)
    # Reuse each input-energy pair across a tile of output energies. Keep
    # ascending CSR input order and skip exactly the same zero coefficients.
    modified += r'''

template<int TILE>
__global__ void diagnosticTiledSourceEnergyKernel(
    const double* angular_F,const double* angular_f,double* source,
    const double* k1,const double* k2,const int* tile_ptr,const int* tile_in,
    int ng,int lanes,double dg,bool legacy_dg) {
    const int lane=blockIdx.x*blockDim.x+threadIdx.x;
    if(lane>=lanes)return;
    const int out0=blockIdx.y*TILE;
    double sums[TILE]={};
    const int union_tile=blockIdx.y/(64/TILE);
    for(int p=tile_ptr[union_tile];p<tile_ptr[union_tile+1];++p){
        const int input=tile_in[p];
        const size_t src=static_cast<size_t>(input)*lanes+lane;
        const double a=angular_F[src],b=angular_f[src];
        #pragma unroll
        for(int t=0;t<TILE;++t){
            if(out0+t<ng){
                const size_t kernel=static_cast<size_t>(out0+t)*ng+input;
                const double c=k1[kernel],d=k2[kernel];
                if(c!=0. || d!=0.)sums[t]+=a*c+b*d/3.;
            }
        }
    }
    #pragma unroll
    for(int t=0;t<TILE;++t)
        if(out0+t<ng)source[static_cast<size_t>(out0+t)*lanes+lane]=(legacy_dg?dg:1.)*sums[t];
}
'''
    (source / 'src/projected_source.cuh').write_text(modified)
    solver_original = (TEMPLATE / 'source/src/bfpm_solver.cu').read_text()
    anchor = 'void BFPnSolver::stepCoupled(StepProfile* profile) {'
    guard = '''
    if(!phys.no_angle || (grid.Nmu!=11 && grid.Nmu!=21) ||
       grid.Nom!=grid.Nmu || grid.Lu!=2.0 || grid.Lv!=2.0 || phys.a_2<4.99e11)
        throw std::runtime_error("Axial diagnostic source requires no-angle, uniform 11/21, Lu=Lv=2, angular sigma<=1e-6");
'''
    assert solver_original.count(anchor) == 1
    solver_modified = solver_original.replace(anchor, anchor + guard)
    energy_call = '''separatedSourceEnergyKernel<<<source_blocks,block_size,0,stream_secondary>>>(
                        d_full_strict_F_new.data(),d_full_strict_f_new.data(),d_full_secondary_source.data(),
                        d_ker_e1.data(),d_ker_e2.data(),d_ker_e_ptr.data(),d_ker_e_in_idx.data(),'''
    tiled_call = '''diagnosticTiledSourceEnergyKernel<8><<<dim3(source_grid.x,(grid.Ng+7)/8),block_size,0,stream_secondary>>>(
                        d_full_strict_F_new.data(),d_full_strict_f_new.data(),d_full_secondary_source.data(),
                        d_ker_e1.data(),d_ker_e2.data(),d_ker_e_tile_ptr.data(),d_ker_e_tile_in_idx.data(),'''
    assert solver_modified.count(energy_call) == 1
    solver_modified = solver_modified.replace(energy_call, tiled_call)
    (source / 'src/bfpm_solver.cu').write_text(solver_modified)
    patch = ''.join(difflib.unified_diff(original.splitlines(True), modified.splitlines(True),
        fromfile='original/projected_source.cuh', tofile='axial/projected_source.cuh'))
    patch += ''.join(difflib.unified_diff(solver_original.splitlines(True), solver_modified.splitlines(True),
        fromfile='original/bfpm_solver.cu', tofile='axial/bfpm_solver.cu'))
    (OUT / 'axis_source.patch').write_text(patch)
    build = OUT / 'axis_build'
    with (OUT / 'axis_build.log').open('w') as f:
        subprocess.run(['cmake', '-S', str(ROOT), '-B', str(build), f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc', '-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'], stdout=f, stderr=subprocess.STDOUT, check=True)
        subprocess.run(['cmake', '--build', str(build), '--target', 'bfp_full_metric_solver', '-j', '2'],
            stdout=f, stderr=subprocess.STDOUT, check=True)
    write(OUT / 'axis_source_build.json', dict(binary_sha256=digest(build/'bfp_full_metric_solver'),
        patch_sha256=digest(OUT/'axis_source.patch'),
        scope='Diagnostic only: eliminate exactly zero primary angular inputs; all secondary angles retained.'))


if __name__ == '__main__':
    prepare()
