#!/usr/bin/env python3
"""Prepare an isolated, in-memory spherical CUDA solver from the PCG baseline."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_SOURCE = ROOT/'verification/figure9/eq112_113_weak_reference_secondary/water230_pcg_psi_order/source'


def function(text, signature):
    start = text.index(signature)
    brace = text.index('{', start)
    depth = 1
    end = brace+1
    while depth:
        depth += (text[end]=='{')-(text[end]=='}')
        end += 1
    return text[start:end]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected one source anchor, got {text.count(old)}: {old[:100]}')
    return text.replace(old,new,1)


def prepare(source, output, optimize_source=False, joint_angle=None):
    target = output/'source'
    if target.exists():
        raise FileExistsError(f'use a new build directory: {output}')
    output.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source,target)
    src = target/'src/bfpm_solver.cu'
    text = src.read_text()
    if joint_angle is not None:
        if joint_angle != 13 or 'BFPN_WATER230_PRIMARY_SIGMA101' not in text:
            raise ValueError('Expected a sigma101 material solver and the 13x13 sphere grid')
        text = replace_once(text, '(grid.Nmu!=11 && grid.Nmu!=21)',
                            '(grid.Nmu!=11 && grid.Nmu!=13 && grid.Nmu!=21)')
    text = '#include "sphere_cuda.cuh"\n'+text
    original_kernel = function(text,'__global__ void strictEnergyDepositionLaneKernel(')
    kernel = original_kernel.replace('strictEnergyDepositionLaneKernel','sphereEnergyDepositionPlaneKernel',1)
    kernel = replace_once(kernel,'    size_t total\n','    size_t total, double* sphere_plane\n')
    contribution = '            sum -= yz_weight * projectedQMinusThreeHalves(angle_weight_index) * energy_rate / density;'
    kernel = replace_once(kernel,contribution,contribution+'''
            atomicAdd(sphere_plane+spatial, -quadrature_weight*yz_weight*
                projectedQMinusThreeHalves(angle_weight_index)*energy_rate/density);''')
    text = text.replace(original_kernel,original_kernel+'\n\n'+kernel,1)
    initialize = 'void BFPnSolver::initialize(const std::string& data_path) {'
    validation = '''
    const auto& sphere=SphereRun::geometry();
    if (phys.streaming_full || phys.lite_memory || phys.energy_only ||
        !phys.eq15_straggling || phys.legacy_energy || !phys.normalize_initial_mass ||
        grid.Nmu%2!=1 || grid.Nom%2!=1 ||
        !phys.trapezoidal_yz || phys.depth_substeps!=1)
        throw std::runtime_error("Sphere requires full in-memory Eq15, normalized beam, odd angles, trapezoidal yz and no depth substeps");
    if (std::abs(grid.Lx-sphere.length)>1e-9 ||
        !std::isfinite(grid.Ly) || !std::isfinite(grid.Lz) || grid.Ly<=0 || grid.Lz<=0)
        throw std::runtime_error("Sphere requires matching depth and finite positive transverse widths");
    if (phys.primary_dose_exclude_loss || phys.total_primary_dose_exclude_loss ||
        phys.secondary_dose_exclude_loss || phys.secondary_eq24_formula ||
        phys.secondary_dose_slope_only || phys.secondary_dose_scale!=1 ||
        phys.secondary_loss_dose_scale!=1 || phys.catastrophic_loss_local_deposit_energy)
        throw std::runtime_error("Sphere plane scoring currently requires the standard Eq112/113 dose convention");
'''
    text = replace_once(text,initialize,initialize+validation)
    # Preserve the cuboid's Gaussian initialization and retain only its central
    # energy lane for deferred inflow at the curved entrance (O(Ng) storage).
    sig = 'void BFPnSolver::initializeDistribution()'
    old = function(text,sig)
    new = old[:-1]+'''
    std::vector<double> incident_F(grid.Ng), incident_f(grid.Ng);
    const size_t center = static_cast<size_t>(grid.Nz/2)*(grid.Ny+1)+grid.Ny/2;
    // The nearest sampled node is off axis for odd cell counts. Recover
    // the axis value before inject() applies the Gaussian at each node.
    const double y = (grid.Ny/2 - 0.5*grid.Ny)*grid.dy;
    const double z = (grid.Nz/2 - 0.5*grid.Nz)*grid.dz;
    const double to_axis = std::exp(phys.a_1*(y*y+z*z));
    if (!std::isfinite(to_axis))
        throw std::runtime_error("Sphere Gaussian too narrow for the sampled transverse grid");
    for (int ek=0; ek<grid.Ng; ++ek) {
        const size_t k=(static_cast<size_t>(ek)*nyz+center)*n_angle+n_angle/2;
        incident_F[ek]=h_F[k]*to_axis; incident_f[ek]=h_f_F[k]*to_axis;
    }
    sphere_incident_F.allocate(grid.Ng); sphere_incident_f.allocate(grid.Ng);
    sphere_incident_F.copyFromHost(incident_F.data(),grid.Ng);
    sphere_incident_f.copyFromHost(incident_f.data(),grid.Ng);
    applySphereBoundary(d_F.data(),d_f_F.data(),0);
}'''
    text = text.replace(old,new,1)
    # Per-species transport is split at s+ds/2 and s+ds.
    sig = 'void BFPnSolver::stepPrimary(int ping, double t, StepProfile* profile)'
    old = function(text,sig)
    new = old
    marker = '\n    if (!phys.no_angle) {'
    new = replace_once(new,marker,'\n    applySphereBoundary(F_state, f_F_state, t+half_dt, true);\n'+marker)
    marker = '\n    phase_start = Clock::now();\n    primary_energy();'
    new = replace_once(new,marker,'\n    applySphereBoundary(F_state, f_F_state, t+grid.dt, true);\n'+marker)
    text = text.replace(old,new,1)
    sig = 'void BFPnSolver::stepCoupled(StepProfile* profile)'
    old = function(text,sig)
    new = old
    marker = '\n        if (!phys.no_angle) {'
    new = replace_once(new,marker,'\n        applySphereBoundary(F, f_F, sphere_depth+half_dt, F==d_F.data());\n'+marker)
    marker = '\n    };\n    auto save_primary_endpoint'
    new = replace_once(new,marker,'\n        applySphereBoundary(F, f_F, sphere_depth+grid.dt, F==d_F.data());'+marker)
    text = text.replace(old,new,1)
    sig = 'void BFPnSolver::solve(double tFinal)'
    old = function(text,sig)
    new = replace_once(old,'        if (phys.energy_only) {','        sphere_depth=t;\n        if (phys.energy_only) {')
    new = replace_once(new,'        auto diagnostics_start = Clock::now();',
                       '        saveSphereDose(t+grid.dt);\n        auto diagnostics_start = Clock::now();')
    text = text.replace(old,new,1)
    text += '\n'+(HERE/'sphere_methods.inc').read_text()
    if optimize_source:
        text = '#include <tuple>\n#include "source_kernels.cuh"\n'+text
        # Several audit columns repeat the very same reduction of unchanged
        # states. Reuse those scalar results within this diagnostic call.
        sig = 'double BFPnSolver::computeIntegratedDepthDose(bool include_secondary)'
        old = function(text,sig)
        new = replace_once(old,'        auto strict_idd =', '''        using DoseKey = std::tuple<const double*,const double*,const double*,const double*,const double*,
                                   bool,bool,const double*,bool,const double*,const double*,const double*,bool>;
        std::vector<std::pair<DoseKey,double>> dose_cache;
        auto strict_idd =''')
        new = replace_once(new, '                              const double* primary_loss_sigma = nullptr) {',
            '''                              const double* primary_loss_sigma = nullptr) {
            const DoseKey key{F,f_F,S_s,sigma_c,T_c,include_loss,slope_only,source_term,add_source_energy,
                              primary_loss_F,primary_loss_f,primary_loss_sigma,phys.strict_dose_omit_t};
            for (const auto& entry : dose_cache) if (entry.first==key) return entry.second;''')
        new = replace_once(new, '            return reducePartialsToHost(num_blocks);',
            '''            const double score = reducePartialsToHost(num_blocks);
            dose_cache.emplace_back(key,score);
            return score;''')
        text = text.replace(old,new,1)
        shutil.copy2(HERE/'source_kernels.cuh', target/'src/source_kernels.cuh')
        old_energy_launch = '''                    separatedSourceEnergyKernel<<<source_blocks,block_size,0,stream_secondary>>>(
                        d_full_strict_F_new.data(),d_full_strict_f_new.data(),d_full_secondary_source.data(),
                        d_ker_e1.data(),d_ker_e2.data(),d_ker_e_ptr.data(),d_ker_e_in_idx.data(),
                        grid.Ng,static_cast<int>(total/grid.Ng),grid.dg,phys.legacy_secondary_source_dg);'''
        text = replace_once(text, old_energy_launch, '''                    if (std::getenv("BFPN_SOURCE_REFERENCE")) {
'''+old_energy_launch+'''
                    } else if (!std::getenv("BFPN_SOURCE_FLAT")) {
                        constexpr int tile=16;
                        tiledSourceEnergyKernel<tile><<<
                            dim3((total/grid.Ng+127)/128,(grid.Ng+tile-1)/tile),128,0,stream_secondary>>>(
                            d_full_strict_F_new.data(),d_full_strict_f_new.data(),d_full_secondary_source.data(),
                            d_ker_e1.data(),d_ker_e2.data(),d_ker_e_tile_ptr.data(),d_ker_e_tile_in_idx.data(),
                            grid.Ng,static_cast<int>(total/grid.Ng),grid.dg,phys.legacy_secondary_source_dg);
                    } else {
                        fastSourceEnergyKernel<<<source_blocks,block_size,0,stream_secondary>>>(
                            d_full_strict_F_new.data(),d_full_strict_f_new.data(),d_full_secondary_source.data(),
                            d_ker_e1.data(),d_ker_e2.data(),d_ker_e_ptr.data(),d_ker_e_in_idx.data(),
                            grid.Ng,static_cast<int>(total/grid.Ng),grid.dg,phys.legacy_secondary_source_dg);
                    }''')
    src.write_text(text)
    header = target/'src/bfpm_solver.cuh'
    text = header.read_text()
    text = replace_once(text,'class BFPnSolver {','class BFPnSolver {\n    double sphere_depth=0;\n    DeviceArray<double> sphere_incident_F, sphere_incident_f;\n    void applySphereBoundary(double*, double*, double, bool incoming=false);\n    void saveSphereDose(double);')
    header.write_text(text)
    # Carry over the verified cuboid PCG fix: every warp must finish reading
    # pairSum outputs before blockSum reuses the same shared scratch storage.
    angle_src=target/'src/angle_diffusion.cu'
    angle_text=angle_src.read_text()
    before='double2 initial=pairSum(make_double2(rr,rz),sums);\n    double bnorm=blockSum(bb,sums);'
    after=('double2 initial=pairSum(make_double2(rr,rz),sums);\n'
           '    // Finish pairSum reads before reusing shared scratch.\n'
           '    __syncthreads();\n    double bnorm=blockSum(bb,sums);')
    if before in angle_text:
        angle_src.write_text(replace_once(angle_text,before,after))
    elif len(re.findall(r'double2 initial=pairSum\(make_double2\(rr,rz\),sums\);\n'
                        r'(?: *//[^\n]*\n)? *__syncthreads\(\);\n *double bnorm=blockSum\(bb,sums\);',
                        angle_text)) != 1:
        raise ValueError('Could not verify the PCG scratch barrier')
    shutil.copy2(HERE/'sphere_cuda.cuh',target/'src/sphere_cuda.cuh')
    (output/'build_manifest.json').write_text(json.dumps(dict(
        baseline=str(source), baseline_solver_sha256=hashlib.sha256((source/'src/bfpm_solver.cu').read_bytes()).hexdigest(),
        generated_solver_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        generated_sources_sha256={str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(target.rglob('*'))
                                  if p.is_file() and p.suffix in {'.cu','.cuh','.h','.hpp'}},
        optimize_source=optimize_source, joint_angle=joint_angle,
        pcg_shared_scratch_barrier=True,
        geometry='rigid beam frame with absorbing sphere at each transport half step'),indent=2)+'\n')
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,default=HERE/'build-cuda-gaussian')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--joint-angle',type=int,choices=(13,),help='Enable the mirror grid for the material joint source')
    parser.add_argument('--optimize-source',action='store_true',help='Optimize the unchanged source contraction and cache duplicate diagnostic reductions')
    args=parser.parse_args()
    output=args.output.resolve()
    target=prepare(args.source.resolve(),output,args.optimize_source,args.joint_angle)
    if not args.prepare_only:
        cuda_flags='-Xcompiler=-fopenmp'+(' -lineinfo' if args.optimize_source else '')
        subprocess.run(['cmake','-S',str(ROOT/'verification/figure9'),'-B',str(output/'build'),
            f'-DSOURCE={target}','-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc',
            '-DCMAKE_BUILD_TYPE=Release',f'-DCMAKE_CUDA_FLAGS={cuda_flags}'],check=True)
        subprocess.run(['cmake','--build',str(output/'build'),'--target','bfp_full_metric_solver','-j','2'],check=True)
    print(output)

if __name__=='__main__': main()
