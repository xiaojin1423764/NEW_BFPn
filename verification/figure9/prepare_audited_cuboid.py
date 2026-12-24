"""Build a cuboid verification copy, leaving frozen sources and runs intact."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE/'eq112_113_weak_reference_secondary/water230_pcg_psi_order/source'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'Expected exactly one patch anchor: {before[:100]}')
    return text.replace(before, after, 1)


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    target = output/'source'
    if target.exists():
        raise FileExistsError(f'Refusing to replace {target}')
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)
    angle = target/'src/angle_diffusion.cu'
    text = angle.read_text()
    before = ('double2 initial=pairSum(make_double2(rr,rz),sums);\n'
              '    double bnorm=blockSum(bb,sums);')
    after = ('double2 initial=pairSum(make_double2(rr,rz),sums);\n'
             '    // Complete both result reads before reusing shared scratch.\n'
             '    __syncthreads();\n'
             '    double bnorm=blockSum(bb,sums);')
    angle.write_text(replace_once(text, before, after))
    solver = target/'src/bfpm_solver.cu'
    text = solver.read_text()
    before = 'F == d_F.data() && phys.no_spatial_clipping'
    if text.count(before) != 2:
        raise ValueError('Expected the two coupled transverse half-step call sites')
    text = text.replace(before, 'phys.no_spatial_clipping')
    text = replace_once(text,
        '    double max_angular_closure_error = 0.0;\n    for (int ek = 0; ek < grid.Ng - 1; ++ek) {',
        '    double max_angular_closure_error = 0.0;\n    for (int ek = 0; ek < grid.Ng - (phys.projected_source_weak_form ? 0 : 1); ++ek) {')
    text = replace_once(text,
        '            const double source_dg = grid.Lg / source_groups;\n            for (int ek = 0; ek < grid.Ng - 1; ++ek) {',
        '            const double source_dg = grid.Lg / source_groups;\n            for (int ek = 0; ek < grid.Ng - (phys.projected_source_weak_form ? 0 : 1); ++ek) {')
    text = replace_once(text,
        '    if (!has_explicit_angle_kernel) {\n        const size_t last_ptr_base',
        '    if (!has_explicit_angle_kernel && !phys.projected_source_weak_form) {\n        const size_t last_ptr_base')
    solver.write_text(text)
    cfl_patch = HERE.parents[1]/'docs/projected_boltzmann/solver/cuda/patch_transport_cfl.cmake'
    subprocess.run(['cmake', f'-DGENERATED_PROJECT={target}', '-P', str(cfl_patch)], check=True)
    files = [p for p in source.rglob('*') if p.is_file()]
    changed = [str(p.relative_to(source)) for p in files
               if digest(p) != digest(target/p.relative_to(source))]
    assert sorted(changed) == ['src/angle_diffusion.cu', 'src/bfpm_solver.cu',
                               'src/spatial_transport.cu', 'src/spatial_transport.cuh']
    manifest = dict(baseline=str(source), changes=changed,
                    corrections=['PCG pair reduction shared-memory barrier',
                                 '--no-spatial-clipping applies to both populations',
                                 'Weak source includes highest input-energy angular row',
                                 'Transport-only Heun subcycling to CFL <= 0.45'],
                    original_sha256={str(p.relative_to(source)):digest(p) for p in files},
                    generated_sha256={str(p.relative_to(source)):digest(target/p.relative_to(source))
                                      for p in files},
                    required_source_flag='--projected-source-weak-form',
                    dose='Eq.10.8 and Eq.10.9; no source-energy subtraction or loss omission',
                    note='Cuboid only. No sphere changes, physical coefficient changes, or baseline overwrites.')
    (output/'build_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    source = prepare(args.source, args.output)
    if not args.prepare_only:
        build = args.output.resolve()/'build'
        with (args.output/'build.log').open('w') as log:
            subprocess.run(['cmake', '-S', str(HERE), '-B', str(build),
                            f'-DSOURCE={source}', '-DCMAKE_BUILD_TYPE=Release',
                            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc'],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run(['cmake', '--build', str(build), '-j', '2'],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print(build/'bfp_full_metric_solver')


if __name__ == '__main__':
    main()
