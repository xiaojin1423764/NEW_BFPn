#!/usr/bin/env python3
"""Compare Water230 on a slab and at the A pole, with common physics and parallel beams."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re

import numpy as np

import run_bone230_ab_geometry_control as axial
import run_water_radial_energy_sweep as sweep

H = sweep.baseline.helper
FIG = sweep.baseline.FIGURE9
OUT = axial.OUT.with_name('water230-ab-geometry-control')
RAD = sweep.ARCHIVE/'water230/gpu_water230_tables/radial/C'
LOCKED = FIG/'results/water230-primary-sigma101-20261216/angle11/full'
FLUKA_BASE = FIG/'results/water230-chart-deposition-20261215/full'
SEEDS = (1230281, 2230281, 3230281)
X = H.X
SPHERE = dict(BFPN_AB_GEOMETRY_SPHERE='1', BFPN_SPHERE_RADIUS='20',
              BFPN_SPHERE_SOURCE_DEG='0', BFPN_SPHERE_TILT_DEG='0',
              BFPN_SPHERE_PRIMARY_LOSS_ONCE='1')


def load(p):
    return json.loads(p.read_text())


def score_fluka(folder):
    a = {k:H.binary_dose(folder/f'lineage001_fort.{i}', H.TALLY_NAMES[i]).reshape(2000,2).mean(1)
         for i,k in H.BINS.items()}
    np.testing.assert_allclose(sum(a[k] for k in ('chart','backward','outside_chart','cutoff')),
                               a['primary101'], rtol=3e-7, atol=2e-9)
    return np.column_stack([a['beam_primary'], a['beam_primary']+a['chart']])


def fluka(seed):
    old = FLUKA_BASE/str(seed)
    manifest = load(old/'status.json')
    for k,h in manifest['inputs'].items():
        assert H.digest(old/k) == h, k
    original = (old/'lineage.inp').read_text()
    card = next(line for line in original.splitlines() if line.startswith('BEAM '))
    assert float(card[30:40]) != 0.0
    parallel_card = card[:30]+f'{0.:10.1f}'+card[40:]
    parallel = original.replace(card,parallel_card,1)
    assert re.search(r'^BEAMPOS\s+0.0\s+0.0\s+0.0\s*$',parallel,re.M)
    command = [str(H.FLUKA/'bin/rfluka'), '-e', str(old/'lineage_solver'), '-M', '1', 'lineage']
    env = dict(os.environ, FLUPRO=str(H.FLUKA), PATH=str(H.FLUKA/'bin')+os.pathsep+os.environ['PATH'])
    for geometry in ('cuboid','sphere'):
        target = OUT/'fluka'/geometry/str(seed)
        target.mkdir(parents=True, exist_ok=True)
        status = target/'status.json'
        if status.is_file() and load(status).get('state') == 'complete':
            continue
        new = parallel if geometry=='cuboid' else axial.sphere_input(old/'lineage.inp').replace(card,parallel_card,1)
        assert next(line for line in new.splitlines() if line.startswith('BEAM '))[30:40].strip() == '0.0'
        (target/'lineage.inp').write_text(new)
        record = dict(seed=seed, histories=manifest['histories'], geometry=geometry,
                      input_sha256=H.digest(target/'lineage.inp'), archived_input_sha256=H.digest(old/'lineage.inp'),
                      angular_divergence_mrad=0.0, binary_sha256=H.digest(old/'lineage_solver'),command=command)
        H.write(status, dict(state='running', **record))
        H.logged(command,target,'run.log',env)
        text = (target/'lineage001.out').read_text()
        assert 'End of FLUKA' in text and int(re.search(r'Total number of primaries run:\s*(\d+)',text)[1])==manifest['histories']
        a=score_fluka(target)
        assert np.isfinite(a).all() and (a>=0).all() and a.max()>0
        np.savetxt(target/'idd.csv',np.column_stack([X,a]),delimiter=',',comments='',header='depth_cm,primary,total')
        H.write(status, dict(state='complete', **record))
        print(f'FLUKA {geometry} seed {seed} complete',flush=True)


def gpu(geometry, physics):
    path = OUT/'gpu'/physics/geometry
    path.mkdir(parents=True,exist_ok=True)
    status = path/'status.json'
    if status.is_file() and load(status).get('state')=='complete':
        return
    radial = load(RAD/'manifest.json')
    archive = load(LOCKED/'run_manifest.json')
    for file,sha in radial['inputs_sha256'].items():
        assert H.digest(file)==sha, file
    assert H.digest(radial['command'][0])==radial['binary_sha256']
    cmd = radial['command'].copy()
    cmd[cmd.index('--output-dir')+1] = str(path)
    env = {k:v for k,v in radial['environment'].items() if not k.startswith(('BFPN_SPHERE_', 'BFPN_AB_GEOMETRY_'))}
    assert all(archive['environment'][k]==v for k,v in env.items())
    if physics=='cuboid-locked':
        t = Path(archive['command'][archive['command'].index('--straggling-table')+1]); cmd += ['--straggling-table',str(t)]
        key = 'BFPN_PRIMARY_ELASTIC_JUMP'; env[key]=archive['environment'][key]
        # Identical material data selection in the locked and replayed cubes.
        cmd += ['--secondary-data',archive['command'][archive['command'].index('--secondary-data')+1]]
    if geometry=='sphere':
        env.update(SPHERE)
    record = dict(command=cmd,environment=env,binary_sha256=radial['binary_sha256'],geometry=geometry,physics=physics,
                  inputs_sha256={**radial['inputs_sha256'],**{str(Path(k)):H.digest(k) for k in
                  ([str(t),env['BFPN_PRIMARY_ELASTIC_JUMP']] if physics=='cuboid-locked' else [])}})
    log = path/'run.log'
    done = log.is_file() and 'Step 2000, t = 40/40' in log.read_text() and (path/'idd_output.txt').is_file()
    if done:
        assert record == load(path/'manifest.json'), 'Manifest changed before postprocessing'
    else:
        H.write(path/'manifest.json',record)
        H.write(status,dict(state='running'))
        print(f'GPU {physics} {geometry} start',flush=True)
        H.logged(['stdbuf','-oL',*cmd],path,'run.log', {**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**env})
    log = log.read_text()
    pcg = [{k:v for k,v in (word.split('=',1) for word in line.split()[1:])}
           for line in log.splitlines() if line.startswith('PCG_AUDIT ')]
    assert sorted(x['id'] for x in pcg) == ['0','1']
    assert all(x['grid']=='11x11' and float(x['max_true_rel'])<=1e-9 and
               all(int(x[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter')) for x in pcg)
    expected = LOCKED if physics=='cuboid-locked' else RAD
    for k in ('stopping_faces_audit.csv','sigma101_coefficients.csv','secondary_kernel_audit.csv'):
        g, f = H.table(path/k), H.table(expected/k)
        for name in g.dtype.names:
            np.testing.assert_allclose(g[name],f[name],atol=1e-12,rtol=1e-12,err_msg=f'{k} {name}')
    p = H.table(path/'dose_components_audit.csv'); s = H.table(path/'secondary_score_partition.csv')
    for b in (p,s):
        np.testing.assert_allclose(b['depth_cm'],np.arange(1,2001)*.02,atol=2e-11,rtol=0)
    native = np.column_stack([p['primary_continuous'],p['primary_continuous']+s['secondary_continuous']])
    a = native
    if geometry=='sphere':
        H.DENSITY = 1.0
        a,beam = H.remap(H.SphereGeometry(20,0,0),H.continuous_planes(path),verify_native=False)
        np.testing.assert_allclose(beam,native,atol=2e-9,rtol=0)
        np.testing.assert_allclose(a,native,atol=2e-9,rtol=0)
    if physics=='cuboid-locked':
        t0=H.table(path/'straggling_audit.csv'); t1=H.table(LOCKED/'straggling_audit.csv')
        np.testing.assert_array_equal(t0,t1)
        if geometry=='cuboid':
            p0=H.table(LOCKED/'dose_components_audit.csv')['primary_continuous']; s0=H.table(LOCKED/'secondary_score_partition.csv')['secondary_continuous']
            np.testing.assert_allclose(a,np.column_stack([p0,p0+s0]),rtol=1e-8,atol=2e-8)
    else:
        assert H.digest(path/'straggling_audit.csv')==H.digest(RAD/'straggling_audit.csv')
    np.savetxt(path/'idd.csv',np.column_stack([X,a]),delimiter=',',comments='',header='depth_cm,primary,total')
    H.write(status,dict(state='complete',steps=2000))
    print(f'GPU {physics} {geometry} complete',flush=True)


def report():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    groups={}
    for geom in ('cuboid','sphere'):
        root=OUT/'fluka'/geom
        if any(not (root/str(seed)/'idd.csv').is_file() for seed in SEEDS):
            continue
        mat=lambda p:np.column_stack([p['primary'],p['total']])
        ref=np.mean([mat(H.table(root/str(seed)/'idd.csv')) for seed in SEEDS],axis=0)
        sets={'FLUKA':ref}
        for physics in ('sphere-baseline','cuboid-locked'):
            p=OUT/'gpu'/physics/geom/'idd.csv'
            if p.is_file(): sets[physics]=mat(H.table(p))
        groups[geom]=sets
    if len(groups)!=2:
        return
    metrics={geom:{k:sweep.metrics(X,v,sets['FLUKA']) for k,v in sets.items() if k!='FLUKA'} for geom,sets in groups.items()}
    for k in set(groups['cuboid'])&set(groups['sphere']):
        metrics.setdefault('sphere_vs_cuboid',{})[k]=sweep.metrics(X,groups['sphere'][k],groups['cuboid'][k])
    H.write(OUT/'metrics.json',metrics)
    columns={'depth_cm':X}
    names={'FLUKA':'FLUKA','sphere-baseline':'GPU (original T, no elastic jump)', 'cuboid-locked':'GPU (locked cuboid physics)'}
    for geom,sets in groups.items():
        for k,a in sets.items():
            for j,part in enumerate(('primary','total')):columns[f'{geom}_{k}_{part}']=a[:,j]
    np.savetxt(OUT/'idd_comparison.csv',np.column_stack(list(columns.values())),delimiter=',',comments='',header=','.join(columns))
    with PdfPages(OUT/'water230_A_parallel_cuboid_vs_sphere_IDD.pdf') as pdf:
        for norm in (False,True):
            fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            for col,(geom,sets) in enumerate(groups.items()):
                for j,part in enumerate(('Primary','Total = primary + matched direct 101 protons')):
                    for k,a in sets.items():
                        y=a[:,j];ax[j,col].plot(X,100*y/y.max() if norm else y,label=names[k],ls='--' if k=='FLUKA' else '-')
                    ax[j,col].set(title=f'{geom.capitalize()} | {part}',xlim=(0,40),xlabel='Axial depth (cm)',ylabel='% of own peak' if norm else 'MeV/cm per incident proton');ax[j,col].legend(fontsize=8);ax[j,col].grid(alpha=.2)
            fig.suptitle('Water 230 MeV | Single parallel Gaussian beam along AB | 2000 / 500 / 11 × 11');pdf.savefig(fig);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', action='store_true')
    args=parser.parse_args()
    if args.report:
        report()
        return
    OUT.mkdir(exist_ok=True)
    status = OUT/'status.json'
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs=[pool.submit(fluka,seed) for seed in SEEDS]
            for physics in ('sphere-baseline','cuboid-locked'):
                for geom in ('sphere','cuboid'):
                    H.write(status,dict(state='running',gpu=dict(physics=physics,geometry=geom)))
                    gpu(geom,physics)
                    report()
            for job in jobs: job.result()
        report()
    except Exception as e:
        H.write(status,dict(state='failed',error=repr(e)))
        raise
    H.write(status,dict(state='complete'))


if __name__=='__main__': main()
