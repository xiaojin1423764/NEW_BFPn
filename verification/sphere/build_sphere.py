#!/usr/bin/env python3
"""Prepare an isolated, in-memory spherical CUDA solver from the PCG baseline."""
import argparse
import hashlib
import json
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


def prepare(source, output):
    target = output/'source'
    if target.exists():
        raise FileExistsError(f'use a new build directory: {output}')
    output.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source,target)
    src = target/'src/bfpm_solver.cu'
    text = src.read_text()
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
        grid.Ny%2 || grid.Nz%2 || grid.Nmu%2!=1 || grid.Nom%2!=1 ||
        !phys.discrete_angle_delta || !phys.trapezoidal_yz || phys.depth_substeps!=1)
        throw std::runtime_error("Sphere requires full in-memory Eq15, normalized point source, even Ny/Nz, odd angles, trapezoidal yz and no depth substeps");
    if (std::abs(grid.Lx-sphere.length)>1e-9 ||
        grid.Ly/2+1e-10<sphere.radius+std::abs(sphere.center_y) || grid.Lz/2+1e-10<sphere.radius)
        throw std::runtime_error("Grid does not enclose spherical geometry");
    if (phys.primary_dose_exclude_loss || phys.total_primary_dose_exclude_loss ||
        phys.secondary_dose_exclude_loss || phys.secondary_eq24_formula ||
        phys.secondary_dose_slope_only || phys.secondary_dose_scale!=1 ||
        phys.secondary_loss_dose_scale!=1 || phys.catastrophic_loss_local_deposit_energy)
        throw std::runtime_error("Sphere plane scoring currently requires the standard Eq112/113 dose convention");
'''
    text = replace_once(text,initialize,initialize+validation)
    # Enforce a true spatial delta at C, even for direct use of the built binary.
    text = replace_once(text,'void BFPnSolver::initializeDistribution() {',
                        'void BFPnSolver::initializeDistribution() {\n    phys.a_1=1e24;')
    # Per-species transport is split at s+ds/2 and s+ds.
    sig = 'void BFPnSolver::stepPrimary(int ping, double t, StepProfile* profile)'
    old = function(text,sig)
    new = old
    marker = '\n    if (!phys.no_angle) {'
    new = replace_once(new,marker,'\n    applySphereBoundary(F_state, f_F_state, t+half_dt);\n'+marker)
    marker = '\n    phase_start = Clock::now();\n    primary_energy();'
    new = replace_once(new,marker,'\n    applySphereBoundary(F_state, f_F_state, t+grid.dt);\n'+marker)
    text = text.replace(old,new,1)
    sig = 'void BFPnSolver::stepCoupled(StepProfile* profile)'
    old = function(text,sig)
    new = old
    marker = '\n        if (!phys.no_angle) {'
    new = replace_once(new,marker,'\n        applySphereBoundary(F, f_F, sphere_depth+half_dt);\n'+marker)
    marker = '\n    };\n    auto save_primary_endpoint'
    new = replace_once(new,marker,'\n        applySphereBoundary(F, f_F, sphere_depth+grid.dt);'+marker)
    text = text.replace(old,new,1)
    sig = 'void BFPnSolver::solve(double tFinal)'
    old = function(text,sig)
    new = replace_once(old,'        if (phys.energy_only) {','        sphere_depth=t;\n        if (phys.energy_only) {')
    new = replace_once(new,'        auto diagnostics_start = Clock::now();',
                       '        saveSphereDose(t+grid.dt);\n        auto diagnostics_start = Clock::now();')
    text = text.replace(old,new,1)
    text += '\n'+(HERE/'sphere_methods.inc').read_text()
    src.write_text(text)
    header = target/'src/bfpm_solver.cuh'
    text = header.read_text()
    text = replace_once(text,'class BFPnSolver {','class BFPnSolver {\n    double sphere_depth=0;\n    void applySphereBoundary(double*, double*, double);\n    void saveSphereDose(double);')
    header.write_text(text)
    shutil.copy2(HERE/'sphere_cuda.cuh',target/'src/sphere_cuda.cuh')
    (output/'build_manifest.json').write_text(json.dumps(dict(
        baseline=str(source), baseline_solver_sha256=hashlib.sha256((source/'src/bfpm_solver.cu').read_bytes()).hexdigest(),
        generated_solver_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        generated_sources_sha256={str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(target.rglob('*'))
                                  if p.is_file() and p.suffix in {'.cu','.cuh','.h','.hpp'}},
        geometry='rigid beam frame with absorbing sphere at each transport half step'),indent=2)+'\n')
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,default=HERE/'build-cuda')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    output=args.output.resolve()
    target=prepare(args.source.resolve(),output)
    if not args.prepare_only:
        subprocess.run(['cmake','-S',str(ROOT/'verification/figure9'),'-B',str(output/'build'),
            f'-DSOURCE={target}','-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc',
            '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],check=True)
        subprocess.run(['cmake','--build',str(output/'build'),'--target','bfp_full_metric_solver','-j','2'],check=True)
    print(output)

if __name__=='__main__': main()
