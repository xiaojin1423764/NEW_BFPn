#!/usr/bin/env python3
"""Isolated sphere test of PBONE measured electronic T and elastic energy transfer."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FIG9 = HERE.parent/'figure9'
sys.path.insert(0, str(FIG9))
from analyze_water230_source_lineage import read
from build_primary_elastic_jump import modal_remap
from fluka_reference import digest, write
from run_sphere import remap
from spherical_geometry import SphereGeometry

RESULTS = HERE/'results'
ARCHIVE = RESULTS/'bone230-radial-wide-forward-source-chart8'
NARROW = RESULTS/'bone230-radial-primary-local101-dose'
REL = Path('bone230/gpu/radial/C/radial')
OUT = RESULTS/'bone230-radial-peak-shape'
CAL = FIG9/'results/sigma101-material-cases-20261217/fluka/calibration/bone'
DENSITY = 1.757


def table(output):
    samples, paths, audit = [], [], []
    for folder in [CAL/'1240703', CAL/'2240703']:
        r, diag, _, path = read(folder)
        samples.append(r[(r[:,2]==100)&(r[:,7]==1)])
        paths.append(path[:,1])
        audit.append(diag)
    r = np.concatenate(samples)
    track = np.sum(paths, axis=0)
    h = .518
    rate = np.zeros(500)
    rows = [[] for _ in rate]
    bins = []
    for lo in range(0, 500, 20):
        hi=lo+20
        subset=r[(r[:,3]>=1+lo*h)&(r[:,3]<1+hi*h)]
        path = track[lo:hi].sum()
        # Never extrapolate interaction rates into an unobserved energy range.
        if len(subset)==0:
            continue
        if path<=0 or np.max(subset[:,4]-subset[:,3])>1e-5:
            raise ValueError('Nonphysical elastic continuation')
        ratio = np.clip(subset[:,4]/subset[:,3], 1e-12, 1)
        quantiles = np.quantile(ratio, (np.arange(64)+.5)/64)
        lam = subset[:,6].sum()/path
        bins.append([1+lo*h, 1+hi*h, len(subset), path, lam, np.average(1-ratio,weights=subset[:,6])])
        if not np.all(subset[:,6] == 1):
            raise ValueError('Quantile compression requires unit weights')
        for g in range(lo,hi):
            rate[g]=lam/DENSITY # The CUDA jump multiplies by density and path projection.
            dest={}
            for q in quantiles:
                for i,m in modal_remap(q,g):
                    dest.setdefault(i,np.zeros(4))[:] += rate[g]*m/len(quantiles)
            if sum(m[0] for m in dest.values())-rate[g]>1e-12:
                raise ValueError('Elastic operator creates proton number')
            for i,m in dest.items():
                rows[i].append((g,m))
    ptr=np.r_[0,np.cumsum([len(row) for row in rows])]
    filename = output/'bone_elastic_jump.txt'
    with filename.open('w') as handle:
        handle.write(f'500 {ptr[-1]}\n')
        np.savetxt(handle,rate,fmt='%.17g')
        np.savetxt(handle,ptr,fmt='%d')
        for row in rows:
            for g,m in row:
                handle.write(f'{g} '+ ' '.join(f'{v:.17g}' for v in m)+'\n')
    np.savetxt(output/'elastic_rates.csv',bins,delimiter=',',comments='',
               header='lo_MeV,hi_MeV,matched_continuations,track_cm,rate_per_cm,mean_fractional_loss')
    write(output/'elastic_manifest.json',dict(audit=audit,table_sha256=digest(filename),
          scope='Primary ICODE 100 continuation energy jump only; no nuclear angular operator or recoil score.'))
    return filename


def build(output):
    source=output/'cuda/source'
    shutil.copytree(ARCHIVE/'cuda/source',source)
    main=source/'src/main.cu'; s=main.read_text()
    old='''!primary_straggling_scale_table_path.empty() ||
                         !primary_straggling_absolute_table_path.empty()))'''
    assert s.count(old)==1
    # A measured dimensional T is supported in the existing Eq.15 path.
    main.write_text(s.replace(old,'!primary_straggling_scale_table_path.empty()))'))
    cu=source/'src/bfpm_solver.cu'; s=cu.read_text()
    anchor='''    double* f_F_state = d_f_F.data();

    auto primary_energy = [&] {
        if (strict_straggling) {'''
    assert s.count(anchor)==1
    s=s.replace(anchor,'''    double* f_F_state = d_f_F.data();
    const bool bone_jump = phys.material_name == "bone" &&
        std::getenv("BFPN_PRIMARY_ELASTIC_JUMP") != nullptr;
    if (bone_jump && (!strict_straggling || grid.Ng != 500 ||
        grid.energy_min != 1.0 || std::abs(grid.dg-0.518) > 1e-12))
        throw std::runtime_error("Unexpected Bone230 elastic test grid");
    auto elastic = [&] {
        if (bone_jump) elastic_jump::apply(F_state,f_F_state,grid.Ng,
            (grid.Ny+1)*(grid.Nz+1)*grid.Nmu*grid.Nom,grid.Nmu*grid.Nom,
            half_dt*.5,phys.density,stream_primary[0]);
    };

    auto primary_energy = [&] {
        elastic();
        if (strict_straggling) {''')
    old='''            f_F_state = next_f_F;
        } else {'''
    assert s.count(old)==1
    cu.write_text(s.replace(old,'''            f_F_state = next_f_F;
            elastic();
        } else {'''))
    b=output/'cuda/build'
    with (output/'build.log').open('w') as log:
        for cmd in (['cmake','-S',str(FIG9),'-B',str(b),f'-DSOURCE={source}',
                     '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                     '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp -lineinfo'],
                    ['cmake','--build',str(b),'--target','bfp_full_metric_solver','-j','4']):
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    return b/'bfp_full_metric_solver'


def replay(output, run, binary, jump, t, steps):
    # Match the archived 13x13 native cube of the Bone230 run and isolate the primary.
    parent=json.loads((NARROW/REL/'run_manifest.json').read_text())
    env={k:v for k,v in parent['environment'].items() if k!='BFPN_JOINT_BIRTH_SOURCE'}
    cmd=[str(binary),*parent['command'][1:]]
    assert cmd[1]=='2000'
    out=output/run; out.mkdir()
    cmd[cmd.index('--output-dir')+1]=str(out)
    cmd[cmd.index('--time')+1]=str(steps*.02)
    cmd.remove('--save-energy-moments')
    cmd.append('--primary-only')
    if jump: env['BFPN_PRIMARY_ELASTIC_JUMP']=str(jump)
    if t: cmd.extend(['--primary-straggling-absolute-table',str(t)])
    manifest=dict(status='running',command=cmd,environment=env,binary_sha256=digest(binary),
                  new_T_sha256=digest(t) if t else None, elastic_sha256=digest(jump) if jump else None)
    write(out/'run_manifest.json',manifest)
    with (out/'run.log').open('w') as log:
        proc=subprocess.run(cmd,env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**env},
                            stdout=log,stderr=subprocess.STDOUT)
    proc.check_returncode()
    a=np.loadtxt(out/'sphere_dose_local101_planes.csv',delimiter=',',skiprows=1,usecols=(0,1,2,3,4))
    if not np.isfinite(a).all() or abs(a[:,0].max()-steps*.02)>.022:
        raise RuntimeError(f'missing planes: {out}')
    dest=out/'AB'; dest.mkdir()
    remap(dest,SphereGeometry(20,10,0),2000,2000,dy=8/15,plane_file=out/'sphere_dose_local101_planes.csv')
    write(out/'run_manifest.json',{**manifest,'status':'complete'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--steps',type=int,default=1200)
    a=p.parse_args()
    out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    state=out/'gpu_status.json'
    try:
        write(state,dict(state='building'))
        b=build(out)
        t=OUT/'pbone-straggling/zero_path_T.csv'
        j=table(out)
        write(state,dict(state='gpu',run='smoke'))
        replay(out,'smoke',b,j,t,5)
        for name,jump,strag in [('elastic_measured_T',j,t),('measured_T_only',None,t)]:
            write(state,dict(state='gpu',run=name))
            replay(out,name,b,jump,strag,a.steps)
        write(state,dict(state='complete'))
    except Exception as e:
        write(state,dict(state='failed',error=repr(e)))
        raise


if __name__=='__main__': main()
