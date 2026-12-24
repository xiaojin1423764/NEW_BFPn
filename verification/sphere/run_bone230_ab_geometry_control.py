#!/usr/bin/env python3
"""One Gaussian beam along AB: reuse the archived material settings; change geometry only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from build_sphere import HERE, ROOT, prepare, replace_once
from fluka_reference import FLUKA, digest, write

sys.path.insert(0, str(ROOT/'verification/figure9'))
from run_water230_chart_deposition import BINS, TALLY_NAMES, binary_dose  # noqa: E402

CUBOID = ROOT/'verification/figure9/results/sigma101-material-cases-20261217'
OLD = CUBOID/'bone230/angle11/full'
OUT = HERE/'results/bone230-ab-geometry-control'
SEEDS = (1230763, 2230763)
DENSITY = 1.757
MATERIAL_CASES = {'bone230': (DENSITY, SEEDS), 'water100': (1.0, (1100741, 2100741))}
X = (np.arange(2000)+.5)*.02
FLAG = 'BFPN_AB_GEOMETRY_SPHERE'


def logged(command, where, logfile, env=None):
    with (where/logfile).open('a') as log:
        subprocess.run(command, cwd=where, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def build(root):
    work = root/'cuda'
    source = prepare(CUBOID/'source', work)
    path = source/'src/bfpm_solver.cu'
    s = path.read_text()
    s = replace_once(s,'void BFPnSolver::initialize(const std::string& data_path) {',f'''void BFPnSolver::initialize(const std::string& data_path) {{
    if (std::getenv("{FLAG}")) {{''')
    s = replace_once(s,'throw std::runtime_error("Sphere plane scoring currently requires the standard Eq112/113 dose convention");',
                     'throw std::runtime_error("Sphere plane scoring currently requires the standard Eq112/113 dose convention");\n    }')
    s = replace_once(s,'    std::vector<double> incident_F(grid.Ng), incident_f(grid.Ng);',
                     f'    if (!std::getenv("{FLAG}")) return;\n    std::vector<double> incident_F(grid.Ng), incident_f(grid.Ng);')
    s = replace_once(s,'void BFPnSolver::applySphereBoundary(double* F, double* slope, double depth, bool incoming) {',
                     f'void BFPnSolver::applySphereBoundary(double* F, double* slope, double depth, bool incoming) {{\n    if (!std::getenv("{FLAG}")) return;')
    # Both geometries use the cuboid's original integrated diagnostics; no AB remap is needed.
    s = replace_once(s,'        saveSphereDose(t+grid.dt);\n','')
    path.write_text(s)
    bm=work/'build_manifest.json'; m=json.loads(bm.read_text()); m['generated_solver_sha256']=digest(path);m['generated_sources_sha256']['src/bfpm_solver.cu']=digest(path);write(bm,m)
    b=work/'build'
    logged(['cmake','-S',str(ROOT/'verification/figure9'),'-B',str(b),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],root,'build.log')
    logged(['cmake','--build',str(b),'--target','bfp_full_metric_solver','-j','4'],root,'build.log')
    return b/'bfp_full_metric_solver'


def table(path):
    a=np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8')
    assert len(a) and all(np.isfinite(a[k]).all() for k in a.dtype.names if a[k].dtype.kind in 'iuf')
    return a


def gpu(root, binary, geometry, steps=2000, archive=OLD):
    root.mkdir(exist_ok=True)
    m=json.loads((archive/'run_manifest.json').read_text())
    assert all(digest(Path(path))==sha for path,sha in m['inputs'].items())
    cmd=[str(binary),*m['command'][1:]]
    cmd[cmd.index('--output-dir')+1]=str(root)
    if steps!=2000:
        cmd[cmd.index('--time')+1]=str(steps*.02)
    mode={FLAG:'1','BFPN_SPHERE_RADIUS':'20','BFPN_SPHERE_SOURCE_DEG':'0','BFPN_SPHERE_TILT_DEG':'0'} if geometry=='sphere' else {}
    env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**m['environment'],**mode}
    write(root/'run_manifest.json',dict(command=cmd,environment={**m['environment'],**mode},geometry=geometry,binary_sha256=digest(binary),archived_cuboid=str(archive),steps=steps))
    if not (root/'run.log').exists():
        logged(['stdbuf','-oL',*cmd],root,'run.log',env)
    files=('dose_components_audit.csv','secondary_score_partition.csv','sigma101_coefficients.csv',
           'stopping_faces_audit.csv','straggling_audit.csv')
    err={}
    for fi in files:
        t=table(root/fi); ref=table(archive/fi)[:len(t)]
        if 'depth_cm' in t.dtype.names:
            assert len(t)==steps
            np.testing.assert_allclose(t['depth_cm'],np.arange(1,steps+1)*.02,atol=3e-11,rtol=0)
            if geometry=='sphere':
                continue
        if geometry!='sphere' or 'depth_cm' not in t.dtype.names:
            err[fi]=max(float(abs(t[k]-ref[k]).max()) for k in t.dtype.names if t[k].dtype.kind in 'iuf')
            for k in t.dtype.names:
                if t[k].dtype.kind in 'iuf':
                    np.testing.assert_allclose(t[k],ref[k],rtol=1e-8,atol=2e-8,err_msg=f'{fi}: {k}')
                else:
                    np.testing.assert_array_equal(t[k],ref[k])
    ledger=table(root/'cn_energy_ledger.csv'); assert len(ledger)==4*steps
    np.testing.assert_allclose(ledger['cn_residual'],0,rtol=0,atol=3e-10)
    write(root/'status.json',dict(state='complete',steps=steps,archive_max_abs_difference=err,
                                  max_abs_cn_residual=float(abs(ledger['cn_residual']).max())))


def sphere_input(old):
    s=old.read_text()
    s=replace_once(s,'RPP target -4 4 -4 4 0.0 40',
                   'RPP channel -4 4 -4 4 -1 41\nSPH target 0.0 0.0 20.0 20.0')
    s=replace_once(s,'regBH     5 +world -target\nregTarg   5 +target',
                   'regBH     5 +world -channel\nregTarg   5 +channel +target\nregVac    5 +channel -target')
    s=replace_once(s,'ASSIGNMAT   BLCKHOLE     regBH','ASSIGNMAT   BLCKHOLE     regBH\nASSIGNMAT     VACUUM    regVac')
    return s


def fluka(root, seed, case='bone230', density=DENSITY):
    if (root/'idd.csv').is_file() and json.loads((root/'status.json').read_text())['state']=='complete':
        return
    root.mkdir(parents=True)
    original=CUBOID/'fluka/reference'/case/str(seed)
    old=original/'lineage.inp'; s=sphere_input(old)
    (root/'lineage.inp').write_text(s)
    (root/'lineage.f').write_bytes((original/'lineage.f').read_bytes())
    env={**os.environ,'FLUPRO':str(FLUKA),'PATH':str(FLUKA/'bin')+os.pathsep+os.environ['PATH']}
    nh=int(re.search(r'(?m)^START\s+(\d+)\.0\s*$',s)[1])
    write(root/'status.json',dict(state='running',seed=seed,histories=nh,cuboid_input_sha256=digest(old),
                                  sphere_input_sha256=digest(root/'lineage.inp'),hooks_sha256=digest(root/'lineage.f')))
    for args in [('fff','lineage.f'),('lfluka','-o','lineage_solver','lineage.o'),
                 ('rfluka','-e',str(root/'lineage_solver'),'-M','1','lineage')]:
        logged([str(FLUKA/'bin'/args[0]),*args[1:]],root,'run.log',env)
    assert 'Total CPU time used to follow all primary particles' in (root/'lineage001.out').read_text()
    scores={name:density*binary_dose(root/f'lineage001_fort.{unit}',TALLY_NAMES[unit])
            for unit,name in BINS.items()}
    np.testing.assert_allclose(sum(scores[k] for k in ('chart','backward','outside_chart','cutoff')),
                               scores['primary101'],rtol=3e-7,atol=2e-9)
    series={k:v.reshape(2000,2).mean(axis=1) for k,v in scores.items()}
    np.savetxt(root/'idd.csv',np.column_stack((X,*series.values())),delimiter=',',comments='',fmt='%.17g',
               header='depth_cm,'+','.join(series))
    st=json.loads((root/'status.json').read_text());write(root/'status.json',dict(st,state='complete'))


def summarize(root, case='bone230', sphere_only=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager, FontProperties
    f=root/'fluka'
    density, seeds = MATERIAL_CASES[case]
    refs=[table(f/str(seed)/'idd.csv') for seed in seeds]
    for r in refs:
        np.testing.assert_allclose(r['depth_cm'], X, rtol=0, atol=1e-12)
    weights=[json.loads((f/str(seed)/'status.json').read_text())['histories'] for seed in seeds]
    f1,fs=[np.average([d[k] for d in refs],axis=0,weights=weights) for k in ('beam_primary','chart')]
    shapes=[('sphere',(f1,f1+fs))]
    if not sphere_only:
        c=table(CUBOID/f'analysis/{case}_idd.csv')
        shapes.insert(0, ('cuboid',(c['FLUKA_primary_MeV_per_cm'],c['FLUKA_matched_protons_MeV_per_cm'])))
    series={'depth_cm':X};metrics={}
    font='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    fontManager.addfont(font)
    plt.rcParams.update({'font.family':['DejaVu Sans',FontProperties(fname=font).get_name()],'pdf.fonttype':42})
    fig,ax=plt.subplots(2,len(shapes),figsize=(11.7 if len(shapes)==2 else 8.3,8.3),layout='constrained',squeeze=False)
    fig.suptitle(f'{case.capitalize()} 单束几何对照：A 点沿 AB 入射，2000 / 500 / 11×11 / yz14')
    for col,(shape,ref) in enumerate(shapes):
        g=root/'gpu'/shape
        p=density*table(g/'dose_components_audit.csv')['primary_continuous']
        s=density*table(g/'secondary_score_partition.csv')['secondary_continuous']
        metrics[shape]={}
        for row,(label,v,y) in enumerate(zip(('Primary','Primary + 匹配 101 次级'),(p,p+s),ref)):
            series[f'{shape}_GPU_{row}']=v;series[f'{shape}_FLUKA_{row}']=y
            gnorm=np.maximum(v,0)/v.max();fnorm=np.maximum(y,0)/y.max();delta=100*(gnorm-fnorm)
            box={}
            for region,mask in [('0_6',X<6),('0_18',X<18),('0_40',X<40)]:
                box[region]=dict(mae_pp=float(abs(delta[mask]).mean()),rmse_pp=float(np.sqrt(np.mean(delta[mask]**2))),
                                 raw_gap_MeV_per_primary=float(.02*(v-y)[mask].sum()))
            metrics[shape][label]=dict(regions=box,peak_bias_pct=float(100*(v.max()/y.max()-1)))
            q=ax[row,col];q.plot(X,fnorm,'k--',label='FLUKA');q.plot(X,gnorm,color='#256fa4',label='GPU');
            q.set(xlim=(0,40),title=('长方体' if col==0 else '球面边界')+'｜'+label,xlabel='束深（cm）',ylabel='各自峰归 1');q.grid(alpha=.2);q.legend()
    fig.savefig(root/f'{case}_ab_geometry_comparison.pdf')
    plt.close(fig)
    np.savetxt(root/f'idd_{case}_ab_geometry.csv',np.column_stack(tuple(series.values())),fmt='%.17g',delimiter=',',comments='',header=','.join(series))
    write(root/'metrics.json',metrics)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--case',choices=MATERIAL_CASES,default='bone230')
    ap.add_argument('--sphere-only',action='store_true')
    ap.add_argument('--binary',type=Path)
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    r=(a.output or OUT.with_name(f'{a.case}-ab-geometry-control')).resolve()
    r.mkdir(parents=True,exist_ok=a.resume)
    density, seeds = MATERIAL_CASES[a.case]
    archive=CUBOID/a.case/'angle11/full'
    st=r/'status.json'
    try:
        write(st,dict(state='building_and_fluka',grid=[2000,500,11,11,14,14],source='A, along AB'))
        with ThreadPoolExecutor(2) as executor:
            tasks=[executor.submit(fluka,r/'fluka'/str(seed),seed,a.case,density) for seed in seeds]
            binary=a.binary.resolve() if a.binary else r/'cuda/build/bfp_full_metric_solver'
            if a.binary and not binary.is_file():
                raise FileNotFoundError(binary)
            if not a.binary and not (a.resume and binary.is_file()):
                binary=build(r)
            if not a.sphere_only:
                for shape in ('cuboid','sphere'):
                    gpu(r/f'smoke_{shape}',binary,shape,12,archive)
            (r/'gpu').mkdir(exist_ok=a.resume)
            for shape in (('sphere',) if a.sphere_only else ('sphere','cuboid')):
                write(st,dict(state=f'gpu_{shape}',binary_sha256=digest(binary)))
                gpu(r/'gpu'/shape,binary,shape,archive=archive)
            for job in tasks:
                job.result()
        write(st,dict(state='scoring'))
        summarize(r,a.case,a.sphere_only)
        if a.sphere_only:
            from plot_bone230_ab_geometry_idd import export

            write(r/'split_idd_plot_status.json',dict(state='complete',files=export(r,a.case,('sphere',))))
        write(st,dict(state='complete',binary_sha256=digest(binary)))
    except Exception as e:
        write(st,dict(state='failed',error=repr(e)))
        raise


if __name__=='__main__':
    main()
