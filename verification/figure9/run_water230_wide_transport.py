#!/usr/bin/env python3
"""Water230 replay with the full projected transport domain [-2,2] and 21x21 nodes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

import run_water230_wide_birth_control as control
from run_water230_full_fine_t import ROOT, digest, write

OUT = ROOT/'results/water230-wide-transport-angle21-20261228'
ARCHIVE = ROOT/'results/sigma101-material-cases-20261217/source'
BINARY = OUT/'build/bfp_full_metric_solver'
BIRTH = OUT/'input/joint_source_angle21_chart4.bin'
CROSSES = ROOT/'results/cuboid-primary-crossings-20261227/crossings.csv'


def build(archive=ARCHIVE, out=OUT):
    source = out/'source'
    binary = out/'build'/BINARY.name
    shutil.copytree(archive, source, dirs_exist_ok=True)
    p = source/'src/bfpm_solver.cu'
    old = p.read_text()
    # The original guard hard-codes full width 2 for the joint-source table.
    # Allow width 4 at order 21 as well; all numerical kernels stay identical.
    a = '''std::abs(grid.du-2./(grid.Nmu+1))>1.e-12 ||
        std::abs(grid.dv-2./(grid.Nom+1))>1.e-12'''
    b = '''(std::abs(grid.du-2./(grid.Nmu+1))>1.e-12 ||
         std::abs(grid.dv-2./(grid.Nom+1))>1.e-12) &&
        (grid.Nmu!=21 || std::abs(grid.du-4./(grid.Nmu+1))>1.e-12 ||
         std::abs(grid.dv-4./(grid.Nom+1))>1.e-12)'''
    assert old.count(a) == 1
    p.write_text(old.replace(a, '('+b+')'))
    with (out/'build.log').open('w') as log:
        for cmd in (['cmake','-S',str(ROOT),'-B',str(binary.parent),f'-DSOURCE={source}',
                     '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                     '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                    ['cmake','--build',str(binary.parent),'--target',binary.name,'-j','6']):
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    print('CUDA solver built; only the source-table grid guard changed.', flush=True)


def source_inputs():
    before = json.loads(control.BASE.read_text())
    old = Path(before['environment']['BFPN_JOINT_BIRTH_SOURCE'])
    om = old.with_name('joint_source_manifest.json')
    m = json.loads(om.read_text())
    assert digest(old) == before['joint_source_sha256'] == m['file_sha256']
    rows = []
    for name, sha in m['input_manifests'].items():
        p = ROOT.parents[1]/name
        assert digest(p/'manifest.json') == sha
        rows.append(control.joint.read(p))
    np.testing.assert_equal([r[1] for r in rows],m['seeds'])
    path = np.sum([r[3][:,1] for r in rows],axis=0)
    k,cut,ek,coverage,_ = control.joint.energy(np.concatenate([r[0] for r in rows]),path)
    BIRTH.parent.mkdir(parents=True,exist_ok=True)
    data = control.write_birth_table(BIRTH.parent,21,k,cut,ek,coverage,chart_width=4.,acceptance_half_width=2.)
    assert digest(BIRTH) == data['sha256']
    narrow_mesh = control.read(control.BIRTH.parent/'birth_axial_angle11.csv')
    wide_mesh = control.read(BIRTH.parent/'birth_axial_angle21_chart4.csv')
    for name in narrow_mesh.dtype.names:
        np.testing.assert_allclose(narrow_mesh[name],wide_mesh[name],atol=1e-14,rtol=1e-14)
    write(BIRTH.parent/'birth_manifest.json',{'original_history_manifests':m['input_manifests'],
          'archived_source_manifest':str(om),'projection':data,'axis_rates_match_previous_wide_acceptance':True,
          'angular_grid':[21,21],'transport_half_width':2.0,'acceptance_half_width':2.0})
    print('Water230 101 source ready; axial birth rates match the previous ±2 acceptance.',flush=True)


def gpu():
    a = json.loads(control.BASE.read_text())
    b = json.loads((BIRTH.parent/'birth_manifest.json').read_text())
    assert digest(BIRTH) == b['projection']['sha256']
    out = OUT/'gpu'; out.mkdir(exist_ok=True)
    cmd = a['command'].copy(); cmd[0] = str(BINARY)
    for flag,value in [('--nmu','21'),('--nom','21'),('--lu','4'),('--lv','4'),('--output-dir',str(out))]:
        cmd[cmd.index(flag)+1] = value
    switches = {**a['environment'],'BFPN_JOINT_BIRTH_SOURCE':str(BIRTH)}
    assert a['sigma101_sha256'] == digest(switches['BFPN_WATER230_PRIMARY_SIGMA101'])
    assert '--eq15-straggling' in cmd and not any('JUMP' in k for k in switches)
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(switches)
    write(out/'run_manifest.json',{'archived_run':str(control.BASE),'command':cmd,'environment':switches,
          'solver_sha256':digest(BINARY),'source_table_sha256':digest(BIRTH),
          'sigma101_sha256':a['sigma101_sha256'],'T':a['T'],'primary_elastic_jump':False})
    print(f'START Water230 full ±2 transport: {out}',flush=True)
    with (out/'run.log').open('w') as log:
        subprocess.run(['stdbuf','-oL',*cmd],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(out/'run.log').read_text()
    assert 'Step 2000, t = 40/40' in log and 'Solver completed.' in log


def report():
    import matplotlib.pyplot as plt
    read = control.read
    g = OUT/'gpu'; out = OUT/'analysis'; out.mkdir(exist_ok=True)
    for file in ('sigma101_coefficients.csv','stopping_faces_audit.csv','straggling_audit.csv'):
        assert digest(g/file) == digest(control.OLD/'gpu'/file), file
    old = read(control.OUT/'analysis/water230_wide_birth_idd.csv')
    p = read(g/'dose_components_audit.csv'); s = read(g/'secondary_score_partition.csv')
    x = old['depth_cm']
    for d in (p,s): np.testing.assert_allclose(d['depth_cm']-.01,x,rtol=0,atol=2e-11)
    a = p['primary_continuous']; b = s['secondary_continuous']
    primary, secondary, total = a,b,a+b
    fp = old['FLUKA_primary']; ft = old['FLUKA_total_wide']; fs = ft-fp
    models = [('GPU ±1 11×11 / birth ±2',old['GPU_primary'],old['GPU_secondary_wide']),
              ('GPU ±2 21×21 / birth ±2',primary,secondary)]
    norm = lambda y: 100*np.maximum(y,0)/y.max()
    err = lambda d: {'mae':float(abs(d).mean()),'rmse':float(np.sqrt(np.mean(d*d)))}
    m = {'score':'continuous deposition, primary plus direct 101 secondary protons',
         'reference':'same 4000-bin FLUKA runs rebinned to 2000 bins; ±2 birth cut for Total',
         'models':{}}
    for label,f,s in models:
        m['models'][label]={}
        for k,y,v in [('Primary',f,fp),('Total',f+s,ft)]:
            m['models'][label][k]={'normalized_pp':err(norm(y)-norm(v)),'raw_MeV_per_cm':err(y-v),
                 'peak_bias_percent':float(100*(y.max()/v.max()-1)),
                 'GPU_peak_depth_cm':float(x[y.argmax()]),'FLUKA_peak_depth_cm':float(x[v.argmax()])}
        m['models'][label]['secondary_integral_MeV_per_incident']=float(.02*s.sum())
    m['FLUKA_secondary_integral_MeV_per_incident']=float(.02*fs.sum())
    crossing = read(g/'primary_crossing_spectrum.csv')
    ref = np.genfromtxt(CROSSES,delimiter=',',names=True,dtype=None,encoding='utf-8')
    m['primary_crossings'] = []
    for row in ref[ref['case']=='water230']:
        z = row['depth_cm']; keep = np.isclose(z,crossing['depth_cm'],atol=1e-10,rtol=0)
        assert keep.sum()==500
        f,prev,new = float(row['fluka']),float(row['gpu']),float(crossing['number_current'][keep].sum())
        m['primary_crossings'].append({'depth_cm':float(z),'FLUKA':f,'GPU_narrow':prev,'GPU_wide':new,
                'narrow_relative_excess_percent':100*(prev/f-1),'wide_relative_excess_percent':100*(new/f-1)})
    fig,axs=plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
    fig.suptitle('Water230 | same sigma101, paper T and ±2 birth acceptance | full angular-domain control')
    for ax,lab,fun,f,arr in [(axs[0,0],'Primary (own peak = 100%)',norm,fp,[k[1] for k in models]),
        (axs[0,1],'Secondary',lambda y:y,fs,[k[2] for k in models]),
        (axs[1,0],'Total',lambda y:y,ft,[k[1]+k[2] for k in models]),
        (axs[1,1],'Total (own peak = 100%)',norm,ft,[k[1]+k[2] for k in models])]:
        ax.plot(x,fun(f),'k--',label='FLUKA')
        for (name,*_),y,style in zip(models,arr,['C1:','C0-']): ax.plot(x,fun(y),style,label=name)
        ax.set(xlim=(0,40),title=lab,xlabel='Depth (cm)',ylabel='% of own peak' if fun is norm else 'MeV/cm per primary')
        ax.grid(alpha=.2); ax.legend()
    fig.savefig(out/'water230_wide_transport_idd.pdf'); plt.close(fig)
    np.savetxt(out/'water230_wide_transport_idd.csv',np.column_stack([x,fp,fs,ft,old['GPU_primary'],old['GPU_secondary_wide'],
        old['GPU_total_wide'],primary,secondary,total]),delimiter=',',comments='',header='depth_cm,FLUKA_primary,FLUKA_secondary,FLUKA_total,'
        'GPU_narrow_primary,GPU_narrow_secondary,GPU_narrow_total,GPU_wide_primary,GPU_wide_secondary,GPU_wide_total')
    write(out/'water230_wide_transport_metrics.json',m)
    print(json.dumps(m,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    stages={'build':build,'source':source_inputs,'gpu':gpu,'report':report}
    parser.add_argument('stage',choices=['all',*stages]); stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    if stage=='all':
        with ThreadPoolExecutor(2) as pool:
            work=[pool.submit(f) for f in (build,source_inputs)]
            for job in work: job.result()
        gpu(); report()
    else:
        stages[stage]()
