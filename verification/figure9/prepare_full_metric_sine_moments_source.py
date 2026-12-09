"""Add high-precision Eq.25 psi1/psi2 integral output; angular solver unchanged."""
from pathlib import Path
import shutil
import difflib
ROOT=Path(__file__).resolve().parent
source=Path('/tmp/new-bfpn-full-metric-sine-cases-source')
target=Path('/tmp/new-bfpn-full-metric-sine-moments-source')
if target.exists():raise RuntimeError(f'Refusing overwrite {target}')
shutil.copytree(source,target)
p=target/'src/bfpm_solver.cu';old=p.read_text();s=old
a=s.index('__global__ void energyMomentKernel(');b=s.index('\n}',a)+2
part=s[a:b]
part=part.replace('    int NmuNom,','    int NmuNom,\n    int Ny, int Nz, bool trapezoidal_yz,')
x=part.index('        const int angle =');y=part.index('\n    }',x)
part=part[:x]+'''        const int yz = static_cast<int>(lane / NmuNom);
        const int iy = yz / (Nz + 1), iz = yz % (Nz + 1);
        double yz_weight = 1.0;
        if (trapezoidal_yz) {
            if (iy == 0 || iy == Ny) yz_weight *= 0.5;
            if (iz == 0 || iz == Nz) yz_weight *= 0.5;
        }
        sum1 += (F[idx] + F1[idx]) * yz_weight;
        sum2 += (f_F[idx] + f_F1[idx]) * yz_weight;'''+part[y:]
s=s[:a]+part+s[b:]
a=s.index('std::vector<double> BFPnSolver::computeEnergyMoments()');b=s.index('\n}',a)+2
part=s[a:b].replace('grid.Ng, nyz, n_angle,','grid.Ng, nyz, n_angle, grid.Ny, grid.Nz, phys.trapezoidal_yz,')
s=s[:a]+part+s[b:]
a=s.index('void BFPnSolver::saveEnergyMoments(')
s=s[:a]+s[a:].replace('    std::ofstream out(filename);','    std::ofstream out(filename);\n    out << std::setprecision(17);',1)
assert s!=old
p.write_text(s)
(ROOT/'full_metric_sine_moments.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),s.splitlines(True),fromfile='src/bfpm_solver.cu',tofile='src/bfpm_solver.cu')))
print(target)
