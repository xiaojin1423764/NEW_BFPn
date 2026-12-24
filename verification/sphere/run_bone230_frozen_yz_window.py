#!/usr/bin/env python3
"""Isolate transverse-window effects: archived primary source, wider secondary transport."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

import numpy as np

from audit_bone230_core_implementation import DX, HERE, RESULTS, RUN, csv, digest
from fluka_reference import write
from run_sphere import ROOT

OUT = RESULTS/'bone230-dual-frozen-yz31'
HEADERS = ('gpu_frozen_birth_window.cuh', 'gpu_secondary_reaction_moments.cuh')


def patch(archive, dest):
    shutil.copytree(archive, dest)
    src = dest/'src'
    for f in HEADERS:
        shutil.copyfile(HERE/f, src/f)
    f = src/'bfpm_solver.cu'
    s = f.read_text()

    def replace(before, after):
        nonlocal s
        if s.count(before) != 1:
            raise ValueError(f'Archive hook changed: {before!r}')
        s = s.replace(before, after, 1)

    replace('#include "joint_birth_source.cuh"\n\nvoid BFPnSolver::stepCoupled',
            '#include "joint_birth_source.cuh"\n#include "gpu_frozen_birth_window.cuh"\n\nvoid BFPnSolver::stepCoupled')
    start = s.index('void BFPnSolver::stepCoupled(')
    end = s.index('\nvoid BFPnSolver::', start+1)
    prefix, s, suffix = s[:start], s[start:end], s[end:]
    replace('    const auto* joint_path=std::getenv("BFPN_JOINT_BIRTH_SOURCE");', '''    const auto* joint_path=std::getenv("BFPN_JOINT_BIRTH_SOURCE");
    const bool receiving=std::getenv("BFPN_WINDOW_RECEIVE")!=nullptr;
    if (!joint_path || !phys.trapezoidal_yz || grid.Ny!=grid.Nz ||
        (receiving ? (grid.Ny!=15 && grid.Ny!=31) : grid.Ny!=15) ||
        std::abs(grid.dy-8./15)>1.e-13 || std::abs(grid.dz-8./15)>1.e-13)
        throw std::runtime_error("Invalid frozen-source transverse grid");
    static frozen_birth_window::Exchange exchange(grid.Ng,n_angle,receiving);''')
    replace('            if (q1_only_source) {\n                if (joint_path) {', '''            if (receiving) {
                exchange.receive(d_full_secondary_source.data(),grid.Ny,grid.Ng,n_angle,stream_secondary);
            } else if (q1_only_source) {
                if (joint_path) {''')
    replace('half_dt,grid.energy_min,grid.dg,grid.du*grid.dv*grid.dy*grid.dz,stream_secondary);', '''half_dt,grid.energy_min,grid.dg,grid.du*grid.dv*grid.dy*grid.dz,stream_secondary);
                    exchange.publish(d_full_secondary_source.data(),stream_secondary);
                    return;''')
    replace('    save_primary_endpoint();\n    primary_energy();\n    secondary_energy();\n    // T and A', '''    if (receiving) {
        static bool cleared=false;
        if (!cleared) {
            d_F.setZero();
            d_f_F.setZero();
            CUDA_CHECK(cudaDeviceSynchronize());
            cleared=true;
        }
        secondary_energy();
        transport_angle_transport(d_F1.data(), d_f_F1.data(), stream_secondary);
        secondary_energy();
        return;
    }
    save_primary_endpoint();
    primary_energy();
    secondary_energy();
    // T and A''')
    replace('    // species-wise execution order is equivalent to advancing both together.\n    transport_angle_transport(d_F1.data(), d_f_F1.data(), stream_secondary);',
            '    // species-wise execution order is equivalent to advancing both together.')
    replace('        if (!centered_q1_source || phys.projected_source_weak_form) {\n            CUDA_CHECK(cudaMemcpyAsync(d_primary_stage_f_F.data()',
            '        if (!joint_path && (!centered_q1_source || phys.projected_source_weak_form)) {\n            CUDA_CHECK(cudaMemcpyAsync(d_primary_stage_f_F.data()')
    s = prefix+s+suffix
    replace('            d_primary_stage_F.allocate(total_size);',
            '            if (!std::getenv("BFPN_WINDOW_RECEIVE")) d_primary_stage_F.allocate(total_size);')
    replace('            if (!centered_q1_source || phys.projected_source_weak_form)\n                d_primary_stage_f_F.allocate(total_size);',
            '            if (!std::getenv("BFPN_WINDOW_SOCKET") && (!centered_q1_source || phys.projected_source_weak_form))\n                d_primary_stage_f_F.allocate(total_size);')
    replace('void BFPnSolver::saveSphereDose(double depth) {', '''#include "gpu_secondary_reaction_moments.cuh"
void BFPnSolver::saveSphereDose(double depth) {
    if (std::getenv("BFPN_WINDOW_RECEIVE")) {
        static secondary_reaction_tap::Tap tap(grid.Ng,grid.Ny);
        tap.save(d_F1.data(),d_f_F1.data(),grid.Ng,grid.Ny,grid.Nz,
                 grid.Nmu*grid.Nom,grid.du*grid.dv*grid.dy*grid.dz,depth);
    }''')
    f.write_text(s)


def start_pair(root, binary, prior, ny, steps):
    pids = {}
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    env = {**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}, **prior['environment']}
    env.pop('BFPN_SPHERE_SOURCE_AWARE_LOSS', None)
    updated = {'--ny': str(ny), '--nz': str(ny), '--ly': format(ny*8/15,'.17g'),
               '--lz': format(ny*8/15,'.17g'), '--time': format(steps*DX,'.17g')}
    fd = os.memfd_create('bone230_frozen_birth', os.MFD_CLOEXEC)
    os.ftruncate(fd,8*500*169*16*16)
    receive, publish = socket.socketpair()
    children = []
    try:
        for name, peer, receive_mode in [('secondary',receive,True),('primary',publish,False)]:
            out = root/name
            out.mkdir(parents=True)
            cmd = [str(binary),*prior['command'][1:]]
            args = dict(updated) if receive_mode else {'--time':updated['--time']}
            for key, val in {**args,'--output-dir':str(out)}.items():
                cmd[cmd.index(key)+1] = val
            child_env = {**env,'BFPN_WINDOW_SHM':str(fd),'BFPN_WINDOW_SOCKET':str(peer.fileno())}
            if receive_mode:
                child_env['BFPN_WINDOW_RECEIVE']='1'
            with (out/'run.log').open('w') as log:
                proc = subprocess.Popen(cmd, env=child_env, stdout=log, stderr=subprocess.STDOUT,
                                        pass_fds=(fd, peer.fileno()))
            children.append(proc)
            pids[name] = proc.pid
            write(out/'run_manifest.json',dict(command=cmd,pid=proc.pid,source_role=name))
            peer.close()
            if receive_mode:
                # Start the memory-heavy consumer before the narrow producer.
                deadline=time.monotonic()+150
                while time.monotonic()<deadline and proc.poll() is None:
                    if 'Memory estimate:' in (out/'run.log').read_text():
                        break
                    time.sleep(.2)
        write(root/'pids.json',pids)
        while any(proc.poll() is None for proc in children):
            for name, proc in zip(pids,children):
                if proc.poll() not in (None,0):
                    raise RuntimeError(f'{name} returned {proc.returncode}; see {root/name/"run.log"}')
            time.sleep(.3)
        for name, proc in zip(pids,children):
            if proc.returncode:
                raise RuntimeError(f'{name} returned {proc.returncode}; see {root/name/"run.log"}')
    finally:
        for proc in children:
            if proc.poll() is None:
                proc.terminate()
        for proc in children:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for peer in (receive,publish):
            peer.close()
        os.close(fd)


def verify(path, steps, same_grid=False):
    n=2*steps
    nc=path/'primary'
    wc=path/'secondary'
    births=csv(nc/'joint_birth_ledger.csv')
    orig=csv(RUN/'joint_birth_ledger.csv')[:n]
    assert len(births)==n
    for name in births.dtype.names:
        np.testing.assert_allclose(births[name],orig[name],rtol=2e-11,atol=2e-10,err_msg=name)
    base=csv(RUN/'cn_energy_ledger.csv')[:2*n]
    primary=csv(nc/'cn_energy_ledger.csv')
    secondary=csv(wc/'cn_energy_ledger.csv')
    assert len(primary)==len(secondary)==n
    np.testing.assert_array_equal(primary['secondary'],np.zeros(n))
    np.testing.assert_array_equal(secondary['secondary'],np.ones(n))
    pcols=[name for name in primary.dtype.names if name!='call']
    for name in pcols:
        np.testing.assert_allclose(primary[name],base[name][::2],rtol=2e-11,atol=2e-10,err_msg=name)
        if same_grid:
            np.testing.assert_allclose(secondary[name],base[name][1::2],rtol=2e-11,atol=2e-10,err_msg=name)
    np.testing.assert_allclose(secondary['source_energy'],base['source_energy'][1::2],rtol=2e-11,atol=2e-10)
    np.testing.assert_allclose(secondary['cn_residual'],0,atol=3e-10)
    f='sphere_dose_primary_loss_once_planes.csv'
    dose=np.loadtxt(nc/f,delimiter=',',skiprows=1)
    old=np.loadtxt(RUN/f,delimiter=',',skiprows=1,max_rows=len(dose))
    np.testing.assert_array_equal(dose[:,:3],old[:,:3])
    np.testing.assert_allclose(dose[:,3],old[:,3],rtol=2e-11,atol=1e-10)
    if same_grid:
        trial=np.loadtxt(wc/f,delimiter=',',skiprows=1)
        np.testing.assert_array_equal(trial[:,:3],old[:,:3])
        material=np.loadtxt(RUN/'sphere_dose_planes.csv',delimiter=',',skiprows=1,max_rows=len(dose))
        np.testing.assert_array_equal(material[:,:3],old[:,:3])
        np.testing.assert_allclose(trial[:,4],old[:,4]-material[:,3],rtol=2e-11,atol=1e-10)
    return dict(source_halfsteps=n, max_abs_primary_plane_difference=float(abs(dose[:,3]-old[:,3]).max()),
                max_abs_source_energy_rate_difference=float(abs(secondary['source_energy']-base['source_energy'][1::2]).max()),
                max_abs_secondary_CN_residual=float(abs(secondary['cn_residual']).max()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--resume-build',action='store_true')
    opts=p.parse_args()
    out=opts.output.resolve()
    out.mkdir(parents=True,exist_ok=opts.resume_build)
    try:
        prior=json.loads((RUN/'run_manifest.json').read_text())
        archive=Path(prior['command'][0]).parents[1]/'source'
        assert prior['status']=='complete' and digest(prior['command'][0])==prior['binary_sha256']
        assert all(digest(path)==sha for path,sha in prior['inputs_sha256'].items())
        source,build=out/'cuda/source',out/'cuda/build'
        binary=build/'bfp_full_metric_solver'
        if not source.exists():
            patch(archive,source)
        write(out/'status.json',dict(state='building',grid=[2000,500,13,13,31,31],full_yz_span_cm=31*8/15))
        with (out/'build.log').open('w') as log:
            for cmd in (['cmake','-S',str(ROOT/'verification/figure9'),'-B',str(build),f'-DSOURCE={source}',
                         '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                         '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp -lineinfo'],
                        ['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','4']):
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        state=dict(binary_sha256=digest(binary), archived_primary=str(RUN),
                   patches_sha256={f:digest(HERE/f) for f in HEADERS})
        write(out/'status.json',dict(state,state='smoke'))
        if not (opts.resume_build and (out/'smoke_same_window'/'pids.json').exists()):
            start_pair(out/'smoke_same_window',binary,prior,15,8)
        state['same_window_smoke']=verify(out/'smoke_same_window',8,True)
        start_pair(out/'smoke_yz31',binary,prior,31,8)
        state['wide_window_smoke']=verify(out/'smoke_yz31',8)
        write(out/'status.json',dict(state,state='gpu'))
        start_pair(out/'run',binary,prior,31,2000)
        write(out/'status.json',dict(state,state='verifying'))
        state['verified']=verify(out/'run',2000)
        write(out/'status.json',dict(state,state='scoring'))
        from report_bone230_frozen_yz_window import report
        report(out)
        write(out/'status.json',dict(state,state='complete'))
    except Exception as exc:
        write(out/'status.json',dict(state='failed',error=repr(exc)))
        raise


if __name__=='__main__':
    main()
