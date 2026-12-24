#!/usr/bin/env python3
"""Compare the existing energy discretization to SIPG applied to T*psi."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from run_water230_full_fine_t import ROOT, TABLE, checked_input, digest, verify, write

FACTORIAL = ROOT / 'results/water230-sigma-t-factorial-20261217'
OUT = ROOT / 'results/water230-product-straggling-20261217'
START = '    // The second term in Eq. (17): d_E((d_E T) psi).'
END = '\n}\n\n// Integrate the four discrete Eq. (10a)'
VARIANT = ROOT / 'product_straggling_sipg.cuh'


def check_operator(original, changed, out):
    """Compile the exact two operator bodies and exercise their shared flux."""
    def extract(text, name):
        lo = text.index('__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(')
        hi = text.index(END, lo) + 2
        return text[lo:hi].replace('applyStrictEnergyOperator', name)

    src = out / 'operator_check.cpp'
    src.write_text('''#include <algorithm>
#include <cmath>
#include <cassert>
#include <cstdio>
using std::max;
#define __device__
#define __forceinline__ inline
namespace Numerics { constexpr double EPSILON=1e-15; }
struct EnergyVec2 { double x,y; };
''' + extract(original, 'legacy') + '\n' + extract(changed, 'product') + '''
int main() {
    const int n=5;
    const double h=0.31, s[n+1]{}, loss[n]{};
    const EnergyVec2 zero{0.,0.};
    EnergyVec2 field[n]{{.9,.1},{.6,-.2},{.24,.15},{1.1,.11},{1.8,-.17}};
    double t[2*n+1];
    const auto eval = [&](auto op, int g, bool weighted, bool noflux) {
        return op(g,n,g?field[g-1]:zero,field[g],g+1<n?field[g+1]:zero,
                  s,loss,t,h,1.,weighted,true,false,noflux,1.);
    };
    for (bool weighted : {false, true}) {
        std::fill_n(t,2*n+1,.17);
        for (int g=0;g<n;++g) {
            auto a=eval(legacy,g,weighted,true), b=eval(product,g,weighted,true);
            assert(std::abs(a.x-b.x)<1e-12 && std::abs(a.y-b.y)<1e-12);
        }
        for (int i=0;i<2*n+1;++i) t[i]=.2+.03*std::sin(i);
        double sum=0.;
        for (int g=0;g<n;++g) {
            sum += h*eval(product,g,weighted,true).x;
            if (!g || g==n-1) {
                const auto a=eval(legacy,g,weighted,false), b=eval(legacy,g,weighted,true);
                const auto c=eval(product,g,weighted,false), d=eval(product,g,weighted,true);
                assert(std::abs((a.x-b.x)-(c.x-d.x))<1e-12);
            }
        }
        assert(std::abs(sum)<1e-12);
        EnergyVec2 saved[n];
        std::copy_n(field,n,saved);
        for (int g=0;g<n;++g) {
            const double lo=(1.+.1*g)/t[n+g], hi=(1.+.1*(g+1))/t[n+g+1];
            field[g]={.5*(hi+lo),.5*(hi-lo)};
        }
        for (int g=1;g<n-1;++g) {
            auto a=eval(product,g,weighted,false);
            assert(std::abs(a.x)<1e-12 && std::abs(a.y)<1e-12);
        }
        std::copy_n(saved,n,field);
    }
    std::puts("constant T agreement, conserved shared flux, baseline boundary flux, affine T*psi passed");
}
''')
    subprocess.run(['c++', '-O2', '-std=c++17', str(src), '-o', str(out / 'operator_check')], check=True)
    subprocess.run([str(out / 'operator_check')], check=True)


def build():
    OUT.mkdir(parents=True)
    source = OUT / 'source'
    shutil.copytree(FACTORIAL / 'source', source)
    file = source / 'src/bfpm_solver.cu'
    original = file.read_text()
    prefix, rest = original.split(START)
    _, suffix = rest.split(END, 1)
    changed = prefix + VARIANT.read_text().rstrip('\n') + END + suffix
    check_operator(original, changed, OUT)
    file.write_text(changed)
    with (OUT / 'build.log').open('w') as log:
        for cmd in (['cmake', '-S', str(ROOT), '-B', str(OUT/'build'), f'-DSOURCE={source}',
                     '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc', '-DCMAKE_BUILD_TYPE=Release',
                     '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                    ['cmake', '--build', str(OUT/'build'), '--target', 'bfp_full_metric_solver', '-j', '6']):
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def run(angle, steps):
    cfg, hashes = checked_input()
    comparison = (FACTORIAL/'angle21/t_only' if angle == 21 else
                  ROOT/'build-water230-full-fine-t-20261215/new_T')
    ctl = json.loads((comparison/'run_manifest.json').read_text())
    status = json.loads((comparison/'status.json').read_text())
    for name, expected in status['output_sha256'].items():
        assert digest(comparison/name) == expected
    grid = ctl['grid']
    n = grid['ng']
    out = OUT / f'angle{angle}-ng{n}-steps{steps}'
    if (out/'status.json').is_file():
        return
    out.mkdir()
    cmd = ctl['command'].copy()
    cmd[0] = str(OUT/'build/bfp_full_metric_solver')
    for flag, value in [('--output-dir',out),('--time',steps*.02)]:
        cmd[cmd.index(flag)+1] = str(value)
    write(out/'run_manifest.json',dict(grid=grid,command=cmd,comparison=str(comparison),
          comparison_manifest_sha256=digest(comparison/'run_manifest.json'),
          inputs_sha256={**hashes,str(TABLE):digest(TABLE)},binary_sha256=digest(cmd[0]),
          operator_sha256=digest(VARIANT),operator='SIPG on endpoint-interpolated T*psi, baseline boundary flux'))
    print(f'{out.name}: starting', flush=True)
    start=time.monotonic()
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    with (out/'run.log').open('w') as log:
        subprocess.run(['stdbuf','-oL',*cmd],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert digest(out/'sigma101_coefficients.csv') == digest(FACTORIAL/'angle21/t_only/sigma101_coefficients.csv')
    for name in ('straggling_audit.csv','stopping_faces_audit.csv',
                 'weak_source_energy_audit.csv','secondary_kernel_audit.csv'):
        assert digest(out/name) == digest(comparison/name), name
    verify(out,'new',steps,dict(cfg,grid=grid),time.monotonic()-start)
    print(f'{out.name}: passed at {time.monotonic()-start:.1f}s',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angle',type=int,choices=(11,21),default=11)
    args=parser.parse_args()
    if not (OUT/'build/bfp_full_metric_solver').is_file():
        build()
    run(args.angle,12)
    run(args.angle,2000)


if __name__=='__main__':
    main()
