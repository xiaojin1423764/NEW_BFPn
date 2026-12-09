"""Full-metric PCG/Galerkin comparison at 2000/500/11 and common FLUKA S."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from run_pcg_fluka import digest, ROOT

BASE=ROOT/'eq112_113_weak_reference_secondary/full_metric_four_cases'
TABLES={
    'bone': (ROOT/'fluka_unrestricted_stopping/paper_bone_230_primary_stopping001_PBONE_GETLET.csv',
             '0552e6e643a3bfca794621b90fdb1c8bfb84a5e332907b1eac31665929d859d1'),
    'water': (ROOT/'fluka_unrestricted_stopping/water/paper_water_230_stopping001_PWATER_GETLET.csv',
              '684d29dd5e90c61dc1a6aa86febc35fd8fa930b18106cb71983bec84b9131887')}


def run(case,method,smoke=False,angle=11):
    base = BASE if angle == 11 else BASE.with_name('full_metric_four_cases_angle21')
    material='water' if case.startswith('water') else 'bone'
    length=10 if case.endswith('100') else 40
    density=1. if material=='water' else 1.757
    dt=length/2000
    original=ROOT/f'eq112_113_weak_reference_secondary/uv_four_case/{case}/run_manifest.json'
    baseline=json.loads(original.read_text())
    table,expected_hash=TABLES[material]
    assert digest(table)==expected_hash
    if method=='galerkin':
        solver=ROOT/'build-full-metric-sine-cases/bfp_full_metric_solver'
        source=Path('/tmp/new-bfpn-full-metric-sine-cases-source')
        patches=('full_metric_sine_angle.patch','full_metric_sine_cases.patch','fluka_stopping_table.patch')
    else:
        solver=ROOT/'build-pcg-fluka/bfp_full_metric_solver'
        source=Path('/tmp/new-bfpn-pcg-fluka-source')
        patches=('pcg_residual_audit.patch','fluka_stopping_table.patch')
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
    env.pop('BFPN_FULL_METRIC_SINE_ANGLE_FILE',None)
    operator_info={}
    if method=='galerkin':
        operator=base/f'operators/{case}_n{angle}_full_metric.bin'
        metadata=json.loads(operator.with_suffix('.json').read_text())
        assert metadata['case']==case and metadata['material']==material
        assert metadata['small_angle_approximation'] is False
        assert metadata['dt_cm']==dt and metadata['density_g_per_cm3']==density
        assert metadata['n']==angle and metadata['ng']==500
        env.update(BFPN_FULL_METRIC_SINE_ANGLE_FILE=str(operator),
                   BFPN_FULL_METRIC_SINE_DT=str(dt),BFPN_FULL_METRIC_SINE_DENSITY=str(density))
        operator_info={'operator':str(operator),'operator_sha256':digest(operator),
                       'operator_metadata':metadata,'operator_metadata_sha256':digest(operator.with_suffix('.json')),
                       'precompute_sources_sha256':{name:digest(ROOT/name) for name in
                          ('prepare_full_metric_sine_angle.py','prepare_sine_galerkin_angle.py','prepare_water_dst_angle.py')}}
    output=base/case/method/('smoke' if smoke else 'fluka_S')
    output.mkdir(parents=True,exist_ok=False)
    steps=10 if smoke else 2000
    command=baseline['command'].copy();command[0]=str(solver);command[1]=str(steps)
    for flag,value in (('--time',dt*steps),('--lx',dt*steps),('--ny',14),('--nz',14),
                       ('--ng',500),('--nmu',angle),('--nom',angle),('--output-dir',output)):
        command[command.index(flag)+1]=str(value)
    if '--uv-dose-depths' in command:
        index=command.index('--uv-dose-depths');del command[index:index+2]
    command+=['--stopping-table',str(table)]
    for filename,value in baseline.get('inputs_sha256',{}).items():
        assert digest(filename)==value,filename
    started=time.time()
    manifest={
        'case':case,'method':method,'command':command,
        'grid':{'nx':steps,'ny':14,'nz':14,'ng':500,'nmu':angle,'nom':angle},
        'small_angle_approximation':False,'density_g_per_cm3':density,'dt_cm':dt,
        'baseline_manifest':str(original),'baseline_manifest_sha256':digest(original),
        'inputs_sha256':baseline.get('inputs_sha256',{}),
        'stopping_table':str(table),'stopping_table_sha256':digest(table),
        'binary_sha256':digest(solver),'started_unix':started,
        'source_files_sha256':{str(p.relative_to(source)):digest(p) for sub in ('src','include')
                              for p in sorted((source/sub).rglob('*'))
                              if p.is_file() and p.suffix in ('.cu','.cuh','.hpp','.h')},
        'patches_sha256':{name:digest(ROOT/name) for name in patches},
        'angle_method': 'Weighted sine Galerkin + exponential' if method=='galerkin' else 'Q1 + weighted CN + Jacobi PCG',
        'pcg':None if method=='galerkin' else {'tolerance':1e-10,'max_iterations':200,'absolute_breakdown_floor':0.,'audit_significant_rhs_threshold':1e-7},
        **operator_info}
    (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    status=output/'status.json';status.write_text(json.dumps({'complete':False,'started_unix':started}))
    with (output/'run.log').open('w') as log:
        result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        status.write_text(json.dumps({'complete':False,'returncode':result.returncode}))
        raise RuntimeError(f'Solver failed: {output}')
    finalize(case, method, output, steps, dt, table, started, angle)


def finalize(case, method, output, steps, dt, table, started, angle):
    """Validate finished solver files and record status, independently of launch."""
    status = output/'status.json'
    d=np.genfromtxt(output/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(d)==steps and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    np.testing.assert_allclose(d['depth_cm'][-1],dt*steps,rtol=0,atol=1e-10)
    np.testing.assert_allclose(d['primary_material']+d['secondary_material'],
                               np.loadtxt(output/'idd_total_output.txt')[:,1],rtol=0,atol=1e-10)
    s=np.genfromtxt(table,delimiter=',',names=True)
    applied=np.genfromtxt(output/'stopping_faces_audit.csv',delimiter=',',names=True)
    assert len(applied)==501
    expected=np.interp(applied['energy_MeV'],s['energy_MeV'],s['stopping_MeV_per_cm'])
    np.testing.assert_allclose(applied['primary_stopping_MeV_per_cm'],expected,rtol=1e-13,atol=1e-13)
    np.testing.assert_array_equal(applied['primary_stopping_MeV_per_cm'],applied['secondary_stopping_MeV_per_cm'])
    log=(output/'run.log').read_text();extra={}
    if method=='pcg':
        audits=[dict(t.split('=',1) for t in line.split() if '=' in t) for line in log.splitlines() if line.startswith('PCG_AUDIT ')]
        assert len(audits)==2,audits
        for a in audits:
            assert int(a['significant_breakdown'])==0 and int(a['significant_maxiter'])==0,a
            assert float(a['max_true_rel'])<1e-9,a
        (output/'pcg_audit.json').write_text(json.dumps(audits,indent=2)+'\n')
        extra['pcg_max_true_relative_residual']=max(float(a['max_true_rel']) for a in audits)
    else:
        assert f'FULL_METRIC_SINE_GALERKIN loaded grid={angle}x{angle}' in log
    final={'complete':True,'seconds':time.time()-started,'finite_dose_audit_rows':len(d),
           'final_depth_cm':float(d['depth_cm'][-1]),
           'max_stopping_face_error_MeV_per_cm':float(np.max(abs(applied['primary_stopping_MeV_per_cm']-expected))),**extra}
    status.write_text(json.dumps(final,indent=2)+'\n')
    print(json.dumps({'case':case,'method':method,'output':str(output),**final}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=('water100','water230','bone100','bone230'))
    p.add_argument('method',choices=('pcg','galerkin'))
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--angle',type=int,choices=(11,21),default=11)
    args=p.parse_args();run(args.case,args.method,args.smoke,args.angle)
