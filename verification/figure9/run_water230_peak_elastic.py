#!/usr/bin/env python3
"""Water230 same-grid isolated primary elastic-energy jump and read-only scoring ledger."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from run_water230_full_fine_t import ROOT, checked_input, digest, verify, write
from run_discrete_energy_ledger import EXTRA, ENERGY_CAPTURE, STAGE_START

BASE = ROOT / 'build-water230-full-fine-t-20261215'
KERNEL = ROOT / 'primary_elastic_jump_audit/kernel/elastic_jump_64.txt'
PLANES = (6,20,28,30,31,32,32.4,32.56,32.7,32.9,33.2,34)


def patch(source):
    src=source/'src/bfpm_solver.cu'
    txt=src.read_text()
    shutil.copyfile(ROOT/'primary_elastic_jump.cuh',source/'src/primary_elastic_jump.cuh')
    def once(text, old, new):
        if text.count(old)!=1:
            raise RuntimeError(f'Expected exactly one placement: {old}')
        return text.replace(old,new,1)
    extra=once(EXTRA,'bool operators,cudaStream_t stream){','bool operators,cudaStream_t stream,bool by_group=false){')
    extra=once(extra,' for(int g=0;g<ng;++g)for(int j=0;j<7;++j)out[j]+=host[7*g+j];',
                     ' if(by_group)return host;\n for(int g=0;g<ng;++g)for(int j=0;j<7;++j)out[j]+=host[7*g+j];')
    txt=once(txt,'__global__ void strictEnergyDepositionLaneKernel(',extra+'\n__global__ void strictEnergyDepositionLaneKernel(')
    def member(text, start, after, fn):
        i=text.index(start);j=text.index(after,i)
        return text[:i]+fn(text[i:j])+text[j:]
    def cn(part):
        i=part.rindex('\n}')
        return part[:i]+ENERGY_CAPTURE+part[i:]
    txt=member(txt,'void BFPnSolver::strictEnergyStepFullInto(', '\nvoid BFPnSolver::stepCoupled(',cn)
    txt=once(txt,'void BFPnSolver::stepCoupled(StepProfile* profile) {',
                 '#include "primary_elastic_jump.cuh"\n\nvoid BFPnSolver::stepCoupled(StepProfile* profile) {')
    jump='''    const bool jump_enabled=std::getenv("BFPN_PRIMARY_ELASTIC_JUMP")!=nullptr;
    auto jump = [&] {
        if(!jump_enabled) return;
        if(!phys.paper_strict || !phys.eq15_straggling || phys.legacy_energy ||
           phys.material_name!="water" || grid.Ng!=500 || grid.energy_min!=1.0 ||
           std::abs(grid.energy_min+grid.Ng*grid.dg-260.0)>1.e-10) {
            throw std::runtime_error("Unsupported replay for elastic energy jump");
        }
        auto moment = [&] {
            return ledgerMoments(d_F.data(),d_f_F.data(),nullptr,nullptr,nullptr,nullptr,
                grid.Ng,grid.Ny,grid.Nz,n_angle,grid.energy_min,grid.dg,phys.energy_density,
                grid.du*grid.dv*grid.dy*grid.dz,false,false,false,stream_primary[0]);
        };
        const auto before=moment();
        elastic_jump::apply(d_F.data(),d_f_F.data(),grid.Ng,nyz*n_angle,n_angle,
                            half_dt*.5,phys.density,stream_primary[0]);
        const auto after=moment();
        static std::ofstream out("primary_elastic_energy_ledger.csv");
        static int idx=0;
        if(idx==0)out<<"call,dx_cm,number_before,number_after,current_before,current_after\\n";
        out<<std::setprecision(17)<<idx++<<','<<half_dt*.5<<','<<before[6]<<','<<after[6]
           <<','<<before[0]<<','<<after[0]<<'\\n';
    };
'''
    def coupled(part):
        part=once(part,'    auto primary_energy = [&] {',jump+'    auto primary_energy = [&] {\n        jump();')
        part=once(part,'    };\n    auto secondary_energy', '        jump();\n    };\n    auto secondary_energy')
        i=part.index('    auto transport_angle_transport = ')
        j=part.index('    auto save_primary_endpoint = ',i)
        span=part[i:j]
        tr='        if (!phys.no_transport) {'
        assert span.count(tr)==2
        span=span.replace(tr,STAGE_START+tr,1)
        span=once(span,'        if (!phys.no_angle) {','        double ledger_t1=ledger_current();\n        if (!phys.no_angle) {')
        k=span.rindex(tr)
        span=span[:k]+'        double ledger_angle=ledger_current();\n'+span[k:]
        k=span.rindex('    };')
        span=span[:k]+'''        double ledger_t2=ledger_current();
        stage_file<<std::setprecision(17)<<stage_call++<<','<<ledger_secondary<<','
                  <<ledger_before<<','<<ledger_t1<<','<<ledger_angle<<','<<ledger_t2<<'\\n';
'''+span[k:]
        return part[:i]+span+part[j:]
    txt=member(txt,'void BFPnSolver::stepCoupled(', '\nvoid BFPnSolver::stepPrimary(',coupled)
    capture='''        const int capture_steps[] = {'''+','.join(str(round(x/.02)) for x in PLANES)+'''};
        if(std::find(std::begin(capture_steps),std::end(capture_steps),step+1)!=std::end(capture_steps)) {
            auto spectrum=ledgerMoments(d_F.data(),d_f_F.data(),nullptr,nullptr,nullptr,nullptr,
                grid.Ng,grid.Ny,grid.Nz,grid.Nmu*grid.Nom,grid.energy_min,grid.dg,phys.energy_density,
                grid.du*grid.dv*grid.dy*grid.dz,false,false,false,stream_primary[0],true);
            static std::ofstream sf("primary_crossing_spectrum.csv");
            static bool header=false;
            if(!header){sf<<"depth_cm,group,E_lo,E_hi,number_current,energy_current\\n"; header=true;}
            for(int g=0;g<grid.Ng;++g)
                sf<<std::setprecision(17)<<(step+1)*grid.dt<<','<<g<<','<<grid.energy_min+g*grid.dg
                  <<','<<grid.energy_min+(g+1)*grid.dg<<','<<spectrum[7*g+6]<<','<<spectrum[7*g]<<'\\n';
        }
'''
    txt=once(txt,'        double proxy = computeScalarDoseProxy();',capture+'        double proxy = computeScalarDoseProxy();')
    sec_score='''                const double sc = strict_idd(d_F1.data(), d_f_F1.data(), d_S_s.data(), d_sigma_c.data(), d_T_c.data(), false, false, nullptr, false);
                static std::ofstream sp("secondary_score_partition.csv");
                if(audit_step==0)sp<<"depth_cm,secondary_continuous,secondary_material\\n";
                sp<<std::setprecision(17)<<(audit_step+1)*grid.dt<<','<<sc<<','<<sm<<'\\n';
'''
    txt=once(txt,'                const double sms = strict_idd(',sec_score+'                const double sms = strict_idd(')
    src.write_text(txt)


def check_ledgers(out, nx, jump):
    cn=np.genfromtxt(out/'cn_energy_ledger.csv',delimiter=',',names=True)
    stage=np.genfromtxt(out/'transport_angle_ledger.csv',delimiter=',',names=True)
    assert len(cn)==4*nx and len(stage)==2*nx
    assert all(np.isfinite(v[k]).all() for v in (cn,stage) for k in v.dtype.names)
    np.testing.assert_array_equal(cn['secondary'],np.tile([0,1,0,1],nx))
    np.testing.assert_array_equal(stage['secondary'],np.tile([1,0],nx))
    assert np.abs(cn['cn_residual']).max()<1e-9
    paths=np.zeros(nx)
    mass=np.zeros(nx)
    if jump:
        ep=np.genfromtxt(out/'primary_elastic_energy_ledger.csv',delimiter=',',names=True)
        assert len(ep)==4*nx and all(np.isfinite(ep[k]).all() for k in ep.dtype.names)
        np.testing.assert_allclose(ep['dx_cm'],.005,rtol=0,atol=1e-12)
        paths=(ep['current_before']-ep['current_after']).reshape(nx,4).sum(axis=1)
        mass=(ep['number_before']-ep['number_after']).reshape(nx,4).sum(axis=1)
        assert paths.sum()>0.0 and mass.sum()>-1e-10
        # With the energy remap enabled, the first primary CN starts after the first jump.
        initial=ep['current_before'][0]
        final=ep['current_after'][-1]
    else:
        initial=cn['energy_old'][0]
        final=cn['energy_new'][-2]
    final+=cn['energy_new'][-1]
    initial+=cn['energy_old'][1]
    weight=cn['dt']*.5
    removal = (cn['removal_old']+cn['removal_new'])*weight
    stopping = (cn['stopping_old']+cn['stopping_new'])*weight
    catastrophic = (cn['loss_old']+cn['loss_new'])*weight
    source=cn['source_energy']*cn['dt']
    spatial = stage['energy_after_transport1']-stage['energy_before']+stage['energy_after_transport2']-stage['energy_after_angle']
    angular = stage['energy_after_angle']-stage['energy_after_transport1']
    closure=final-initial+removal.sum()-source.sum()-spatial.sum()-angular.sum()+paths.sum()
    assert abs(closure)<1e-7,closure
    keys=['depth_cm','primary_stopping','secondary_stopping','primary_catastrophic','secondary_catastrophic',
          'T_energy_moment','source_injection','material_removal','net_removal','elastic_energy_exit','elastic_number_below_Emin',
          'spatial_current_change','angular_current_change']
    def sums(v):return v.reshape(nx,4).sum(axis=1)
    xx=np.arange(1,nx+1)*.02
    bins=np.column_stack((xx,sums(stopping*(1-cn['secondary'])),sums(stopping*cn['secondary']),
        sums(catastrophic*(1-cn['secondary'])),sums(catastrophic*cn['secondary']),
        sums(removal-stopping-catastrophic),sums(source),sums(removal),sums(removal-source),paths,mass,
        spatial.reshape(nx,2).sum(axis=1),angular.reshape(nx,2).sum(axis=1)))
    np.savetxt(out/'binned_ledger.csv',bins,delimiter=',',comments='',header=','.join(keys))
    write(out/'ledger_summary.json',dict(initial=initial,final=final,closure=closure,
        integrated={k:float(v.sum()) for k,v in zip(keys[1:],bins.T[1:])},
        cn_max_abs_residual=float(np.abs(cn['cn_residual']).max()),
        meaning='CN and jump entries are MeV per incident per depth bin except number. Elastic energy exit includes recoil plus subcutoff residual; 0<=residual<=Emin*lost number for a nonnegative state. It is not scored as local dose. Spatial/angle entries are measured stage changes.'))
    part=np.genfromtxt(out/'secondary_score_partition.csv',delimiter=',',names=True)
    dose=np.genfromtxt(out/'dose_components_audit.csv',delimiter=',',names=True)
    np.testing.assert_allclose(part['depth_cm'],xx,rtol=0,atol=2e-11)
    np.testing.assert_array_equal(part['secondary_material'],dose['secondary_material'])
    if nx==2000:
        spec=np.genfromtxt(out/'primary_crossing_spectrum.csv',delimiter=',',names=True)
        assert len(spec)==len(PLANES)*500 and all(np.isfinite(spec[k]).all() for k in spec.dtype.names)
        np.testing.assert_allclose(spec['depth_cm'],np.repeat(PLANES,500),rtol=0,atol=2e-11)


def run(work,name,nx,jump,base):
    folder=work/name;folder.mkdir()
    template=json.loads((BASE/'new_T/run_manifest.json').read_text())
    for p,h in template['inputs_sha256'].items():assert digest(p)==h
    cmd=template['command'].copy();cmd[0]=str(work/'build/bfp_full_metric_solver')
    cmd[cmd.index('--time')+1]=str(nx*.02)
    cmd[cmd.index('--output-dir')+1]=str(folder)
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    if jump: env['BFPN_PRIMARY_ELASTIC_JUMP']=str(KERNEL)
    write(folder/'run_manifest.json',dict(command=cmd,steps=nx,binary_sha256=digest(cmd[0]),
        solver_source_sha256=digest(work/'source/src/bfpm_solver.cu'),
        jump_header_sha256=digest(work/'source/src/primary_elastic_jump.cuh'),
        inputs_sha256=template['inputs_sha256'],elastic_table_sha256=digest(KERNEL) if jump else None,
        environment={'BFPN_PRIMARY_ELASTIC_JUMP':str(KERNEL)} if jump else {},
        scope='Full coupled replay; new T both species. Optional empirical primary energy-only elastic transfer; unchanged angle and catastrophic rates, no elastic recoil deposition added.'))
    print(f'Starting {name}',flush=True)
    start=time.monotonic()
    with (folder/'run.log').open('w') as f:
        subprocess.run(['stdbuf','-oL',*cmd],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    elapsed=time.monotonic()-start
    check_ledgers(folder,nx,jump)
    if not jump:
        a=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        ref=np.genfromtxt(BASE/'new_T/dose_components_audit.csv',delimiter=',',names=True)
        for col in a.dtype.names:np.testing.assert_allclose(a[col],ref[col][:nx],rtol=0,atol=1e-11)
    verify(folder,'new',nx,base,elapsed)
    print(f'Completed and verified {name} in {elapsed:.2f} s',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path);p.add_argument('--resume',action='store_true')
    args=p.parse_args();work=args.work.resolve()
    base,_=checked_input()
    expected=json.loads((KERNEL.parent/'validation_64.json').read_text())
    assert expected['complete'] and digest(KERNEL)==expected['table_sha256']
    if not args.resume:
        work.mkdir(parents=True)
        template=json.loads((BASE/'new_T/run_manifest.json').read_text())
        for name,expected in template['source_sha256'].items():
            assert digest(BASE/'source'/name)==expected
        source=work/'source';shutil.copytree(BASE/'source',source);patch(source)
        with (work/'build.log').open('w') as log:
            subprocess.run(['cmake','-S',str(ROOT),'-B',str(work/'build'),f'-DSOURCE={source}',
                            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['cmake','--build',str(work/'build'),'--target','bfp_full_metric_solver','-j','6'],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    for label,nx,jump in [('smoke_off',12,False),('smoke_on',12,True),('elastic_on',2000,True),('elastic_off',2000,False)]:
        path=work/label/'status.json'
        if args.resume and path.exists() and json.loads(path.read_text())['complete']:continue
        run(work,label,nx,jump,base)


if __name__=='__main__':main()
