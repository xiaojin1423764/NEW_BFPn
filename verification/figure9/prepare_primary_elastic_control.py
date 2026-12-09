"""Opt-in primary-only elastic jump half-steps around unchanged CN/PCG."""
import shutil
import subprocess

from score_elastic_primary_continuation import OUT
from run_low_energy_stopping_audit import ROOT,write,digest


def main():
    source=OUT/'source';base=ROOT/'water230_nonuniform_primary_verified/source'
    if not source.exists():
        shutil.copytree(base,source)
        shutil.copyfile(ROOT/'primary_elastic_jump.cuh',source/'src/primary_elastic_jump.cuh')
        p=source/'src/bfpm_solver.cu';s=p.read_text()
        anchor='void BFPnSolver::stepPrimary(int ping, double t, StepProfile* profile) {'
        assert s.count(anchor)==1
        s=s.replace(anchor,'#include "primary_elastic_jump.cuh"\n\n'+anchor)
        a=s.index(anchor);b=s.index('\nvoid BFPnSolver::stepPrimaryEnergyOnly',a)
        part=s[a:b]
        anchor='    auto phase_start = Clock::now();\n    primary_energy();'
        call='''    elastic_jump::apply(F_state,f_F_state,grid.Ng,
        (grid.Ny+1)*(grid.Nz+1)*grid.Nmu*grid.Nom,grid.Nmu*grid.Nom,
        half_dt,phys.density,stream_primary[0]);
'''
        assert part.count(anchor)==1;part=part.replace(anchor,call+'\n'+anchor)
        anchor='    if(std::getenv("BFPN_FULL_MODEL_CAPTURE"))angleAuditCapture(F_state,f_F_state,grid.Ng,grid.Nmu*grid.Nom,grid.Ny,grid.Nz,grid.du,grid.dv,grid.dy,grid.dz,"end");'
        assert part.count(anchor)==1;part=part.replace(anchor,call+'\n'+anchor)
        s=s[:a]+part+s[b:];p.write_text(s)
        diff=subprocess.run(['diff','-u',str(base/'src/bfpm_solver.cu'),str(p)],capture_output=True,text=True)
        assert diff.returncode==1;(OUT/'elastic_jump.patch').write_text(diff.stdout)
    else:assert digest(source/'src/primary_elastic_jump.cuh')==digest(ROOT/'primary_elastic_jump.cuh')
    with (OUT/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(OUT/'build'),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(OUT/'build'),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    write(OUT/'source_manifest.json',{'base_sha256':digest(base/'src/bfpm_solver.cu'),
          'patched_sha256':digest(source/'src/bfpm_solver.cu'),'jump_header_sha256':digest(ROOT/'primary_elastic_jump.cuh'),
          'binary_sha256':digest(OUT/'build/bfp_full_metric_solver'),
          'scope':'Opt-in no-transverse primary-only elastic ENERGY remap. CN/PCG kernels and angle diffusion unchanged. SSP RK2 jump in Strang outer half-steps; no subtraction from existing S/T; jump energy transfer separately diagnostic, not assigned to local primary dose.'})


if __name__=='__main__':main()
