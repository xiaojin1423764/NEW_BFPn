#!/usr/bin/env python3
"""Build and run an isolated, primary-only Water230 Eq. (4) control."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

FIG9 = Path(__file__).resolve().parents[1]
RESULTS = FIG9/'results'
WORK = RESULTS/'water230-eq4-elastic-split'
REFERENCE = RESULTS/'cuboid-primary-crossings-20261227/water230/gpu'
SOURCE = RESULTS/'cuboid-primary-phase-20261227/gpu-build/source'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'Invalid source anchor: {old[:120]}')
    return source.replace(old, new)


def logged(cmd, directory, file, env=None):
    with (directory/file).open('w') as stream:
        subprocess.run(cmd, cwd=directory, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)


def build():
    b = WORK/'gpu-build'; b.mkdir(parents=True, exist_ok=True)
    src = b/'source'
    if not src.exists():
        shutil.copytree(SOURCE, src)
    header = 'elastic_split.cuh'
    shutil.copyfile(Path(__file__).with_name(header), src/'src'/header)
    s = (SOURCE/'src/bfpm_solver.cuh').read_text()
    s = replace_once(s, 'class BFPnSolver {', 'namespace eq4_split { class Operator; }\n\nclass BFPnSolver {')
    s = replace_once(s, '    cublasHandle_t cublas_handle;', '    std::unique_ptr<eq4_split::Operator> eq4_elastic_split;\n    cublasHandle_t cublas_handle;')
    (src/'src/bfpm_solver.cuh').write_text(s)
    s = (SOURCE/'src/bfpm_solver.cu').read_text()
    s = replace_once(s, '#include "projected_weights.cuh"', '#include "projected_weights.cuh"\n#include "elastic_split.cuh"')
    s = replace_once(s, '    std::vector<double> h_sig_trg(grid.Ng);', '''    std::vector<double> h_sig_trg(grid.Ng), h_sig_trg_full(grid.Ng);
    const char* split_arg=std::getenv("BFPN_EQ4_SPLIT_DEG");
    const double cutoff=split_arg?std::stod(split_arg):180.0;
    if(!std::isfinite(cutoff)||cutoff<3.0||cutoff>180.0)
        throw std::runtime_error("Eq. (4) split angle must be between 3 and 180 degrees");
    const bool split=cutoff<180;
    if(split && (!phys.primary_only || !phys.paper_strict || phys.no_angle || grid.Nmu*grid.Nom>121))
        throw std::runtime_error("Eq. (4) prototype requires primary-only strict transport and at most 121 angle nodes");
    const double t0=2*std::pow(std::sin(cutoff*eq4_split::pi/360),2);
    std::vector<std::vector<eq4_split::Element>> elastic_elements(grid.Ng);''')
    s = replace_once(s, '        double mixture = 0.0;\n        for (const auto& elem : composition) {',
                      '        double mixture = 0.0, small_mixture=0.0;\n        for (const auto& elem : composition) {')
    s = replace_once(s, '''            mixture += elem.weight * avogadro / atomicMassNumber(elem.Z) * sigma_atom_cm2;
        }
        h_sig_trg[i] = mixture;
    }

    d_sig_trg.copyFromHost(h_sig_trg.data(), grid.Ng);''', '''            mixture += elem.weight * avogadro / atomicMassNumber(elem.Z) * sigma_atom_cm2;
            if(split) {
                const double A=elem.weight*avogadro/atomicMassNumber(elem.Z)*rutherford_length*rutherford_length*1.e4;
                elastic_elements[i].push_back({A,2*screened});
                small_mixture+=2*eq4_split::pi*A*eq4_split::transportPrimitive(t0,2*screened);
            }
        }
        h_sig_trg_full[i]=mixture;
        h_sig_trg[i]=split?small_mixture:mixture;
    }
    if(split) {
        const auto option=[](const char* name,int fallback){
            const auto* p=std::getenv(name);return p?std::stoi(p):fallback;
        };
        const int nt=option("BFPN_EQ4_COS_QUAD",1024), nphi=option("BFPN_EQ4_PHI_QUAD",1024);
        if(nt<64||nphi<64||nphi%4) throw std::runtime_error("Eq. (4) angular quadrature is invalid");
        std::cout<<"Eq. (4) elastic split: "<<cutoff<<" deg; quadrature "<<nt<<" x "<<nphi<<std::endl;
        eq4_elastic_split=std::make_unique<eq4_split::Operator>(grid.Nom,grid.Nmu,grid.Ng,
            grid.Ny,grid.Nz,grid.du,grid.dv,phys.density,grid.dt,cutoff,nt,nphi,elastic_elements);
        std::ofstream audit("eq4_sigma_tr_full.csv");
        audit<<"group,energy_MeV,sigma_tr_full_mass,sigma_tr_small_mass\\n"<<std::setprecision(17);
        for(int g=0;g<grid.Ng;++g) audit<<g<<','<<grid.energy_min+(g+.5)*grid.dg<<','
            <<h_sig_trg_full[g]<<','<<h_sig_trg[g]<<'\\n';
    }
    d_sig_trg.copyFromHost(h_sig_trg.data(), grid.Ng);''')
    s = replace_once(s, '''        auto ledger_t1=ledger_current();
        if (!phys.no_angle) {''', '''        auto ledger_t1=ledger_current();
        std::array<double,2> eq4_first{},eq4_second{};
        double eq4_after_first=0,eq4_before_second=0;
        const double eq4_quadrature=grid.dg*grid.du*grid.dv*grid.dy*grid.dz;
        if(eq4_elastic_split) {
            eq4_first=eq4_elastic_split->step(F,f_F,stream,eq4_quadrature);
            eq4_after_first=ledger_current()[6];
        }
        if (!phys.no_angle) {''')
    s = replace_once(s, '''        auto ledger_angle=ledger_current();
        if (!phys.no_transport) {''', '''        if(eq4_elastic_split) {
            eq4_before_second=ledger_current()[6];
            eq4_second=eq4_elastic_split->step(F,f_F,stream,eq4_quadrature);
        }
        auto ledger_angle=ledger_current();
        if(eq4_elastic_split) {
            static std::ofstream audit("eq4_split_leakage.csv");
            if(stage_call==0) audit<<"step,forward_outside,backward,small_angle_boundary,maximum_hard_balance_error\\n";
            const double r1=ledger_t1[6]-eq4_after_first-eq4_first[0]-eq4_first[1];
            const double r2=eq4_before_second-ledger_angle[6]-eq4_second[0]-eq4_second[1];
            const double residual=std::max(std::abs(r1),std::abs(r2));
            if(residual>1e-12) throw std::runtime_error("Eq. (4) hard angular current does not balance");
            audit<<std::setprecision(17)<<stage_call+1<<','<<eq4_first[0]+eq4_second[0]<<','
                 <<eq4_first[1]+eq4_second[1]<<','<<eq4_after_first-eq4_before_second<<','<<residual<<'\\n';
        }
        if (!phys.no_transport) {''')
    (src/'src/bfpm_solver.cu').write_text(s)
    logged(['cmake','-S',str(FIG9),'-B',str(b/'build'),f'-DSOURCE={src}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'], b, 'configure.log')
    logged(['cmake','--build',str(b/'build'),'--target','bfp_full_metric_solver','-j','6'],b,'build.log')
    return b/'build/bfp_full_metric_solver'


def run(tag, cutoff, depth, nt, nphi, compile_first):
    binary = build() if compile_first else WORK/'gpu-build/build/bfp_full_metric_solver'
    path = WORK/tag; path.mkdir(exist_ok=False)
    cfg = json.loads((REFERENCE/'run_manifest.json').read_text()); cmd=cfg['command']; opts=cfg['environment']
    cmd[0] = str(binary)
    assert '--eq15-straggling' in cmd and '--straggling-table' not in cmd and '--primary-only' in cmd
    assert 'BFPN_PRIMARY_ELASTIC_JUMP' not in opts and 'BFPN_JOINT_BIRTH_SOURCE' not in opts
    cmd[cmd.index('--time')+1] = str(depth)
    cmd[cmd.index('--output-dir')+1] = str(path)
    steps = [int(x) for x in opts['BFPN_NUMBER_AUDIT'].split() if int(x) <= round(depth/.02)]
    opts['BFPN_NUMBER_AUDIT'] = ' '.join(map(str,steps or [round(depth/.02)]))
    opts['BFPN_DUMP_PRIMARY_PHASE'] = ' '.join(str(x) for x in (300,1000,1400,1628) if x in steps)
    opts.update(BFPN_EQ4_SPLIT_DEG=str(cutoff), BFPN_EQ4_COS_QUAD=str(nt), BFPN_EQ4_PHI_QUAD=str(nphi))
    cmd.append('--primary-dose-exclude-loss')
    cfg['comparison'] = str(REFERENCE)
    (path/'run_manifest.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(path, flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.setdefault('OMP_NUM_THREADS','8');env.update(opts)
    logged(['stdbuf','-oL',*cmd],path,'run.log',env)
    for name in ('sigma101_coefficients.csv','stopping_faces_audit.csv','straggling_audit.csv'):
        if (path/name).read_bytes() != (REFERENCE/name).read_bytes():
            raise RuntimeError(f'Input changed: {name}')
    (path/'complete').touch()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag');p.add_argument('--cutoff',type=float,default=15)
    p.add_argument('--depth',type=float,default=34);p.add_argument('--nt',type=int,default=1024)
    p.add_argument('--nphi',type=int,default=1024);p.add_argument('--build',action='store_true')
    a=p.parse_args();run(a.tag,a.cutoff,a.depth,a.nt,a.nphi,a.build)

if __name__=='__main__':
    main()
