#!/usr/bin/env python3
"""Matched proton IDD experiment for Water100, Bone100, Bone230."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np

from analyze_water230_source_lineage import CENTERS, EMIN, H, NG, read
from build_water230_joint_source import LABELS, THETA, energy, project, rates
from run_full_metric_case import TABLES
from run_water230_chart_deposition import BINS, FLUKA, TALLY_NAMES, binary_dose, hooks
from run_water230_full_fine_t import ROOT, digest
from run_water230_peak_elastic import check_ledgers

WORK = ROOT/'results/sigma101-material-cases-20261217'
EXTERNAL = ROOT.parents[2]/'BFPn_GPU'
ARCHIVE = ROOT/'results/water230-primary-sigma101-20261216'
CASES = ('water100', 'bone100', 'bone230')
CALIBRATION = {'water': (110, 1210701, 2210701), 'bone': (240, 1240703, 2240703)}
REFERENCE = {'water100': (1100741, 2100741), 'bone100': (1100753, 2100753),
             'bone230': (1230763, 2230763)}
DENSITY = {'water': 1., 'bone': 1.757}


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def material(case):
    return case.rstrip('0123456789')


def deck(case, beam, seed, histories):
    key = f'{material(case)}_{case[len(material(case)):]}'
    path = EXTERNAL/f'fluka_inputs/paper_homogeneous/{key}/paper_{key}.inp'
    s = path.read_text()
    beam_card, = re.findall(r'(?m)^BEAM .+$', s)
    if abs(float(beam_card[10:20]))*1000 != beam:
        s = s.replace(beam_card, beam_card[:10]+f'{-beam/1000:10g}'+beam_card[20:])
    s, matched = re.subn(r'(?m)^(RANDOMIZ\s+1\.0\s+)\d+$',rf'\g<1>{seed}',s)
    assert matched == 1
    rows = ['USERDUMP       100.0      49.0       0.0       1.0                    ELCONT',
            'USERWEIG       0.0       0.0       0.0       0.0       0.0       3.0']
    for u in (57, *range(81,87)):
        name = TALLY_NAMES[u]
        rows.extend([f'USRBIN          10.0      DOSE     -{u}.0       4.0       4.0      40.0{name}',
            'USRBIN          -4.0      -4.0       0.0         1         1      4000&',
            f'AUXSCORE      USRBIN  PROTON         0.0{name:>10}{name:>10}'])
    s, matched = re.subn(r'(?m)^START +[^\n]+$', '\n'.join([*rows,f'START     {histories:10.1f}']),s)
    assert matched == 1
    return s


def tracks(out):
    def load(k):
        return np.loadtxt(out/f'lineage001_{k}.csv', delimiter=',', skiprows=1, ndmin=2)
    ev, stack, starts, tag = map(load, ('NUCLEAR_EVENTS','STACK_PROTONS','TRANSPORT_START','BIRTH_COHORT'))
    event_codes = {(int(r[0]),*r[4:7]): int(r[2]) for r in ev}
    direct = stack[np.array([r[2]==0 and event_codes.get((int(r[0]),*r[5:8]))==101 for r in stack])]
    x,y,z = direct[:,10:13].T
    group = np.where(direct[:,8]<1,4,np.where(z<=0,2,np.where((abs(x)>z)|(abs(y)>z),3,1)))
    np.testing.assert_array_equal(tag, np.column_stack([direct[:,0],direct[:,4],group,direct[:,8]]))
    expected = {(int(r[0]),int(r[1])):int(r[2]) for r in tag}
    np.testing.assert_array_equal(starts[:,6],[expected.get((int(r[0]),int(r[1])),0) for r in starts])
    assert np.count_nonzero(starts[:,6]) == len(tag)
    return {BINS[80+j]: int(np.sum(group==j)) for j in range(1,5)}


def fluka_one(job, depth_bins=4000):
    case, beam, seed, histories, out = job
    out.mkdir(parents=True, exist_ok=True)
    if (out/'status.json').exists() and json.loads((out/'status.json').read_text())['complete']:
        return out
    (out/'lineage.inp').write_text(deck(case, beam, seed, histories))
    (out/'lineage.f').write_text(hooks(histories))
    env = dict(os.environ, FLUPRO=str(FLUKA), PATH=str(FLUKA/'bin')+os.pathsep+os.environ['PATH'])
    state = dict(complete=False, case=case, beam_MeV=beam, histories=histories, seed=seed)
    write(out/'status.json', state)
    for stage, args in [('compile',['fff','lineage.f']),('link',['lfluka','-o','lineage_solver','lineage.o']),
            ('run',['rfluka','-e',str(out/'lineage_solver'),'-M','1','lineage'])]:
        with (out/f'{stage}.log').open('w') as log:
            subprocess.run([str(FLUKA/'bin'/args[0]),*args[1:]],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert 'Total CPU time used to follow all primary particles' in (out/'lineage001.out').read_text()
    names = ('NUCLEAR_EVENTS','GEN_PROTONS','STACK_PROTONS','RESTART','PRIMARY_REMOVAL','TRANSPORT_START','BIRTH_COHORT')
    files = {f'lineage001_{k}.csv': digest(out/f'lineage001_{k}.csv') for k in names}
    write(out/'manifest.json', dict(state,files=files,deck_sha256=digest(out/'lineage.inp'),hooks_sha256=digest(out/'lineage.f')))
    birth_counts = tracks(out)
    _, diag, _, _ = read(out)
    assert all(diag[k]==0 for k in ('gen_101_ambiguous','gen_101_continuation','stack_101_without_match','primary_restarts_after_101')), diag
    scores = {k:binary_dose(out/f'lineage001_fort.{u}',TALLY_NAMES[u],depth_bins)*DENSITY[material(case)] for u,k in BINS.items()}
    assert all(np.isfinite(a).all() and a.min()>=0 for a in scores.values())
    np.testing.assert_allclose(sum(scores[k] for k in ('chart','backward','outside_chart','cutoff')),
                               scores['primary101'],rtol=3e-7,atol=2e-9)
    np.testing.assert_allclose(scores['primary101']+scores['remaining_protons'],scores['all_protons'],rtol=3e-7,atol=2e-9)
    assert np.min(scores['remaining_protons']-scores['beam_primary'])>=-1e-7
    np.savetxt(out/'dose.csv',np.column_stack([(np.arange(depth_bins)+.5)*.01,*scores.values()]),
               delimiter=',', comments='', header=','.join(('depth_cm',*scores)))
    write(out/'status.json', dict(state,complete=True,birth_counts=birth_counts,lineage=diag))
    print(f'FLUKA finished {case} {beam} MeV {seed}: {diag["events_101"]} primary code 101 events', flush=True)
    return out


def run_fluka(histories, workers):
    jobs=[]
    for m, (beam, *seeds) in CALIBRATION.items():
        case = 'water100' if m=='water' else 'bone230'
        for seed in seeds:
            jobs.append((case, beam, seed, histories, WORK/'fluka/calibration'/m/str(seed)))
    for case,seeds in REFERENCE.items():
        for seed in seeds:
            jobs.append((case, int(case[len(material(case)):]), seed, histories, WORK/'fluka/reference'/case/str(seed)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fluka_one, j) for j in jobs]
        errors=[]
        for job,f in zip(jobs,futures):
            try:
                f.result()
            except Exception as exc:
                print(f'FAILED FLUKA {job}: {exc!r}', flush=True)
                errors.append(exc)
        if errors:
            raise ExceptionGroup('FLUKA jobs failed', errors)


def build():
    source = WORK/'source'
    shutil.copytree(ARCHIVE/'source',source,dirs_exist_ok=True)
    solver = source/'src/bfpm_solver.cu'
    text = solver.read_text()
    archive_manifest = json.loads((ARCHIVE/'angle21/full/run_manifest.json').read_text())
    for name, sha in archive_manifest['source_sha256'].items():
        assert digest(source/'src'/name) == sha
    for before,after in (
        ('if (phys.material_name != "water" || grid.Ng != 500 || grid.energy_min != 1.0 ||\n            std::abs(grid.dg - .518) > 1.e-12 || std::abs(phys.density - 1.) > 1.e-12 ||',
         'if ((phys.material_name != "water" && phys.material_name != "bone") || grid.Ng != 500 || grid.energy_min != 1.0 ||\n            std::abs(grid.dg - .518) > 1.e-12 ||'),
        ('Primary sigma101 table requires the Water230 500-group setup','Primary sigma101 table requires the water/bone 500-group setup'),
        ('phys.legacy_secondary_source_dg || phys.material_name!="water" || grid.Ng!=500 ||',
         'phys.legacy_secondary_source_dg || (phys.material_name!="water" && phys.material_name!="bone") || grid.Ng!=500 ||'),
        ('std::abs(grid.dv-2./(grid.Nom+1))>1.e-12 || std::abs(phys.density-1.)>1.e-12)) {','std::abs(grid.dv-2./(grid.Nom+1))>1.e-12)) {'),
        ('Unsupported grid or energy rule for the Water230 joint birth source','Unsupported grid or energy rule for the water/bone joint birth source')):
        assert text.count(before)==1,before
        text=text.replace(before,after)
    solver.write_text(text)
    with (WORK/'build.log').open('w') as log:
        for cmd in (['cmake','-S',str(ROOT),'-B',str(WORK/'build'),f'-DSOURCE={source}',
                     '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                     '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                    ['cmake','--build',str(WORK/'build'),'--target','bfp_full_metric_solver','-j','6']):
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('CUDA build complete',flush=True)



def readcsv(path):
    return np.genfromtxt(path, delimiter=',', names=True)


def inputs(m):
    return EXTERNAL/'BFPn_CPU_Solver'/m



def write_birth_table(out, n, k, cut, ek, coverage, chart_width=2.0, *, acceptance_half_width=None):
    prob,frac,mu=project(48,384,n,chart_width,acceptance_half_width=acceptance_half_width)
    prob2,frac2,_=project(24,192,n,chart_width,acceptance_half_width=acceptance_half_width)
    rate=rates(k,cut,ek,frac)
    diff=float(np.abs(rate[:,:,4,0]-rates(k,cut,ek,frac2)[:,:,4,0]).max())
    assert diff<1.2e-4,diff
    l1=float(np.abs(prob-prob2).sum(axis=2).max())
    assert l1<.025,l1
    op=prob*mu[None,:,None]**2/mu[None,None,:]**3
    np.testing.assert_allclose(op @ mu**3,frac[:,:,1]*mu[None,:]**2,atol=2e-14,rtol=0)
    active=np.flatnonzero((prob>0).any(axis=(1,2)))
    suffix='' if chart_width==2.0 else f'_chart{chart_width:g}'
    file=out/f'joint_source_angle{n}{suffix}.bin'
    with file.open('wb') as f:
        np.array([812303,NG,n,n,len(active),len(LABELS)],dtype='<i4').tofile(f)
        np.ascontiguousarray(k[active],dtype='<f4').tofile(f)
        np.ascontiguousarray(op[active],dtype='<f4').tofile(f)
        np.asarray(rate,dtype='<f8').tofile(f)
    keys=[f'{name}_{unit}' for name in LABELS for unit in ('rate_per_cm','birth_energy_MeV_per_cm')]
    np.savetxt(out/f'birth_axial_angle{n}{suffix}.csv',np.column_stack((CENTERS,coverage,rate[:,n*n//2].reshape(NG,-1))),
               delimiter=',',comments='',header=','.join(['energy_MeV','nearby_births','sample_path_cm',*keys]))
    return dict(sha256=digest(file),chart_width=chart_width,
                acceptance_half_width=chart_width if acceptance_half_width is None else acceptance_half_width,
                max_transport_rate_quad_diff_cm_inverse=diff,max_row_L1_quad_diff=l1)

def prep(m):
    out = WORK/'inputs'/m
    out.mkdir(parents=True,exist_ok=True)
    _, *seeds=CALIBRATION[m]
    dirs = [WORK/'fluka/calibration'/m/str(seed) for seed in seeds]
    for p in dirs:
        assert json.loads((p/'status.json').read_text())['complete']
    rows=[read(p) for p in dirs]
    original = np.loadtxt(inputs(m)/'cross_total.txt')
    assert original.shape == (NG,)
    tab = original.copy()
    path=sum(r[3][:,1] for r in rows)
    counts=sum(r[3][:,5] for r in rows)
    weighted=sum(r[3][:,6] for r in rows)
    grouped=[]
    for i in range(0,NG,20):
        sl=slice(i,i+20)
        x=float(CENTERS[sl].mean())
        l=float(path[sl].sum())
        n=float(counts[sl].sum())
        rate=float(weighted[sl].sum())/l if l else 0.
        grouped.append((x, EMIN+i*H, n, l, rate, n>=200 and EMIN+i*H>=11))
    grouped=np.asarray(grouped)
    usable=grouped[:,5].astype(bool)
    x,y=grouped[usable][:,[0,4]].T
    assert np.isfinite(y).all() and len(x)>2
    for case in CASES:
        if material(case)==m:
            beam=int(case[len(m):]); assert x[0]<=beam-4 and x[-1]>=beam+4, (case,x)
    keep=(CENTERS>=x[0])&(CENTERS<=x[-1])
    tab[keep]=np.interp(CENTERS[keep],x,y)
    sigma=out/'primary_sigma101_cm_inverse.txt'
    np.savetxt(sigma,tab,fmt='%.17g')
    np.savetxt(out/'sigma101_bins.csv',grouped,delimiter=',',comments='',
               header='center_MeV,low_edge_MeV,events101,weighted_path_cm,sigma101_cm_inverse,reliable')
    k,cut,ek,coverage,r=energy(np.concatenate([v[0] for v in rows]),path)
    axis_rates={}
    for n in (11,21):
        axis_rates[n] = write_birth_table(out,n,k,cut,ek,coverage)
    write(out/'manifest.json',dict(material=m,density_g_per_cm3=DENSITY[m],calibration={str(p):digest(p/'manifest.json') for p in dirs},
        source_proton_samples=len(r),rate_override_MeV=x[[0,-1]].tolist(),rate_sha256=digest(sigma),
        unmodified_sigma_sha256=digest(inputs(m)/'cross_total.txt'),angle_edges_deg=THETA.tolist(),joint=axis_rates,
        rate_construction='Weighted primary 101 count / actual weighted path in 20-group bins. Interpolate reliable centres with >=200 events and low edge >=11 MeV. Use original rate outside.',
        birth_construction='Direct new protons from beam-proton ICODE 101 only; nine group windows; parent-to-child energy ratio remap; drop children below 1 MeV, backward, or outside forward chart.'))
    print(f'{m}: input tables validated; sigma coverage {x[0]:.2f}–{x[-1]:.2f} MeV; {len(r)} primary-101 daughter protons',flush=True)


def gpu(case, n, steps):
    m=material(case)
    d=WORK/'inputs'/m
    out=WORK/case/f'angle{n}'/('full' if steps==2000 else 'smoke')
    out.mkdir(parents=True,exist_ok=True)
    statefile=out/'status.json'
    if statefile.exists() and json.loads(statefile.read_text())['complete']:
        return out
    binary=WORK/'build/bfp_full_metric_solver'
    old=np.loadtxt(inputs(m)/'cross_total.txt')
    table,expected=TABLES[m]
    assert expected==digest(table)
    sig=d/'primary_sigma101_cm_inverse.txt'
    birth=d/f'joint_source_angle{n}.bin'
    meta=json.loads((d/'manifest.json').read_text())
    assert digest(sig)==meta['rate_sha256'] and digest(birth)==meta['joint'][str(n)]['sha256']
    assert digest(inputs(m)/'cross_total.txt')==meta['unmodified_sigma_sha256']
    cmd=[str(binary),'2000','--ny','14','--nz','14','--ng','500','--nmu',str(n),'--nom',str(n),
         '--time',str(steps*.02),'--lx','40','--ly','8','--lz','8','--lu','2','--lv','2','--sigma-e','1',
         '--sigma-yz','0.3','--energy-min','1','--energy',case[len(m):],'--material',m,'--data',str(inputs(m)),
         '--energy-model','eq15','--eq15-straggling','--paper-strict','--normalize-initial-mass','--trapezoidal-yz',
         '--cache-strict-energy-factors','--no-cross-section-calibration','--no-bone-stopping-correction',
         '--no-bone-straggling-correction','--no-spatial-clipping','--profile-steps','--output-dir',str(out),
         '--projected-source-weak-form','--stopping-table',str(table),'--save-energy-moments']
    if m=='water':
        cmd += ['--straggling-table',str(ROOT/'measured_T_repair/fine_water_T/zero_path_absolute_T.csv')]
    opts={'BFPN_JOINT_BIRTH_SOURCE':str(birth),'BFPN_WATER230_PRIMARY_SIGMA101':str(sig)}
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(opts)
    write(out/'run_manifest.json',dict(case=case,command=cmd,environment=opts,nx=2000,ng=NG,angle=n,yz=14,steps_run=steps,
          density_g_per_cm3=DENSITY[m],binary_sha256=digest(binary),inputs={str(p):digest(p) for p in [table,sig,birth,*(inputs(m).glob('*.txt')),
          *([Path(cmd[-1])] if m=='water' else [])]},material_input_manifest_sha256=digest(d/'manifest.json')))
    start=time.time()
    write(statefile,dict(complete=False,state='running',steps=steps,started_unix=start))
    print(f'GPU starting {case} {n}x{n}, {steps} depth steps',flush=True)
    try:
        with (out/'run.log').open('w') as log:
            subprocess.run(['stdbuf','-oL',*cmd],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        coeff=readcsv(out/'sigma101_coefficients.csv')
        np.testing.assert_array_equal(coeff['primary_loss'],np.loadtxt(sig))
        for v in ('secondary_loss','old_source'):
            np.testing.assert_array_equal(coeff[v],old)
        check_ledgers(out,steps,False)
        dose=readcsv(out/'dose_components_audit.csv')
        sec=readcsv(out/'secondary_score_partition.csv')
        assert len(dose)==len(sec)==steps
        assert all(np.isfinite(a[key]).all() for a in (dose,sec) for key in a.dtype.names)
        np.testing.assert_allclose(dose['depth_cm'],np.arange(1,steps+1)*.02,rtol=0,atol=2e-11)
        np.testing.assert_allclose(sec['depth_cm'],dose['depth_cm'],rtol=0,atol=2e-11)
        joint=readcsv(out/'joint_birth_ledger.csv')
        cn=readcsv(out/'cn_energy_ledger.csv')
        cn=cn[cn['secondary']==1]
        assert len(joint)==len(cn)==2*steps and np.sum(joint['gpu_E'])>0
        np.testing.assert_array_equal(joint['dx_cm'],cn['dt'])
        np.testing.assert_allclose(joint['gpu_E'],cn['source_energy'],rtol=8e-14,atol=1e-14)
        for unit in ('E','N'):
            wanted=sum(joint[f'{part}_{unit}'] for part in ('cutoff','backward','outside_chart','transported'))
            np.testing.assert_allclose(joint[f'all_{unit}'],wanted,atol=1e-14,rtol=1e-12)
            np.testing.assert_allclose(joint[f'gpu_{unit}'],joint[f'transported_{unit}'],atol=1e-14,rtol=1e-6)
        audits=[dict(field.split('=',1) for field in line.split() if '=' in field)
                for line in (out/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
        assert len(audits)==2 and {a['id'] for a in audits}=={'0','1'}
        for a in audits:
            assert a['grid']==f'{n}x{n}' and float(a['max_true_rel'])<1e-9
            assert all(int(a[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
    except Exception as exc:
        write(statefile,dict(complete=False,state='failed',steps=steps,error=repr(exc)))
        raise
    files=('dose_components_audit.csv','secondary_score_partition.csv','joint_birth_ledger.csv','ledger_summary.json')
    write(statefile,dict(complete=True,state='complete',steps=steps,started_unix=start,elapsed_seconds=time.time()-start,
        source_checksum=digest(birth),audits=audits,output_sha256={f:digest(out/f) for f in files}))
    print(f'GPU completed {case} {n}x{n}, {steps} steps in {time.time()-start:.0f}s',flush=True)
    return out


def wait_for(paths, stage):
    stage_pid=int((WORK/f'{stage}.pid').read_text())
    while not all(p.is_file() and (p.suffix!='.json' or json.loads(p.read_text())['complete']) for p in paths):
        proc=Path(f'/proc/{stage_pid}/status')
        if not proc.exists() or re.search(r'(?m)^State:\s+Z\b',proc.read_text()):
            raise RuntimeError(f'{stage} exited before generating {paths}')
        time.sleep(3)


def gpu_queue():
    queue=[(case,n) for case in CASES for n in (11,21)]
    qfile=WORK/'queue_status.json'
    state={f'{c}_angle{n}':'queued' for c,n in queue}
    write(qfile,state)
    def prepare(m):
        _, *seeds=CALIBRATION[m]
        wait_for([WORK/'fluka/calibration'/m/str(s)/'status.json' for s in seeds],'fluka')
        prep(m)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={m:pool.submit(prepare,m) for m in ('water','bone')}
        wait_for([WORK/'build/bfp_full_metric_solver'],'build')
        for case,n in queue:
            key=f'{case}_angle{n}'
            try:
                tasks[material(case)].result()
                if case!='bone230':
                    state[key]='smoke'; write(qfile,state)
                    gpu(case,n,10)
                state[key]='running'; write(qfile,state)
                gpu(case,n,2000)
                state[key]='complete'; write(qfile,state)
            except Exception as exc:
                state[key]='failed'; write(qfile,state)
                print(f'FAILED {key}: {exc!r}',flush=True)
                import traceback
                traceback.print_exc()
                continue
            try:
                from report_sigma101_material_cases import report
                report()
            except Exception as exc:
                print(f'Reporting after {key}: {exc!r}',flush=True)
                import traceback
                traceback.print_exc()
    if any(s!='complete' for s in state.values()):
        raise RuntimeError(f'Some queued runs failed: {state}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('fluka','build','queue'))
    p.add_argument('--histories',type=int,default=200000)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    if a.stage=='fluka':
        run_fluka(a.histories,a.workers)
    elif a.stage=='build':
        build()
    else:
        gpu_queue()


if __name__=='__main__':
    main()
