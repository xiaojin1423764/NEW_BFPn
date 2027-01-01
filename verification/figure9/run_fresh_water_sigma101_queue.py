#!/usr/bin/env python3
"""Fresh FLUKA sigma101 and per-case direct-101 source queue; keep the baseline lock read-only."""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import analyze_water230_source_lineage as lineage
import build_water230_joint_source as joint
import run_sigma101_material_cases as mat
import run_water_energy_sweep as old_sweep
from run_water230_chart_deposition import BINS, TALLY_NAMES, binary_dose, hooks
from run_water230_full_fine_t import digest
from run_water230_source_lineage import scorer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sphere'))
import run_bone230_offaxis_control as sphere
from run_sphere import SphereGeometry

OUT = HERE / 'results/water-fresh-sigma101-330-250-20261230'
LOCK = HERE / 'cuboid_baseline.lock.json'
LOCKED = json.loads(LOCK.read_text())['cases']['water100']['runs']['11']
OLD330 = old_sweep.OUT
N, STEPS, ANGLES, CAL_BINS = 500, 2000, 11, 1000
HIST = 200_000
CAL_HIST = 300_000
BATCH = {330: (100, 150, 200, 230, 280, 320), 250: (100, 150, 200, 230)}
CAL = {330: (24, 75, 140, 205, 270, 338), 250: (24, 75, 140, 200, 258)}
LG = {330: 329., 250: 259.}
FLUKA = mat.FLUKA
TAGS = ('NUCLEAR_EVENTS','GEN_PROTONS','STACK_PROTONS','RESTART','PRIMARY_REMOVAL')
DOSE_TOL = 2e-9


def set_energy(low, high, n, *, source=False):
    h = (high-low)/n
    centers = low+(np.arange(n)+.5)*h
    lineage.CENTERS = centers
    if source:
        for mod in (joint, mat):
            mod.NG, mod.EMIN, mod.H, mod.CENTERS = n, low, h, centers
        joint.EDGES = np.linspace(low, high, n+1)
    return centers


def change_card(text, beam, seed):
    row, = [v for v in text.splitlines() if v.startswith('BEAM ')]
    w = -old_sweep.momentum_fwhm_for_one_mev(beam)
    text = text.replace(row, row[:10]+f'{-beam/1000:10.4f}{w:10.7f}'+row[30:], 1)
    text, n = re.subn(r'(?m)^(RANDOMIZ +1\.0 +)\d+$', rf'\g<1>{seed}', text)
    assert n == 1
    return text


def score_grid(text, low, high, n):
    text, a = re.subn(r'NBIN=500,', f'NBIN={n},', text)
    text, b = re.subn(r'EMIN=1\.0D0, EMAX=260\.0D0', f'EMIN={low:.1f}D0, EMAX={high:.1f}D0', text)
    assert a == b == 1
    return text


def calibration_config(cap, beam, seed):
    base = mat.deck('water230', beam, seed, CAL_HIST)
    deck = change_card(base, beam, seed).replace('RPP target -4 4 -4 4 0.0 40','RPP target -20 20 -20 20 0.0 90')
    assert 'RPP target -20 20 -20 20 0.0 90' in deck
    deck = '\n'.join(v for v in deck.splitlines() if not v.startswith(('USRBIN ', 'AUXSCORE ', 'USERWEIG ')))+'\n'
    return deck, score_grid(scorer(CAL_HIST), 0., cap, CAL_BINS)


def energy_top(beam):
    return 330. if beam > 250 else 260.


def cuboid_config(beam, seed, depth):
    deck = change_card(mat.deck('water230',beam,seed,HIST),beam,seed)
    deck, a = re.subn(r'(?m)^(RPP target -4 4 -4 4 0\.0 )40$', rf'\g<1>{depth}', deck)
    deck, b = re.subn(r'(?m)^(USRBIN +10\.0 +DOSE +-\d+\.0 +4\.0 +4\.0) +40\.0',
                      lambda m:m[1]+f'{depth:10.1f}', deck)
    deck, c = re.subn(r'(?m)^(USRBIN +-4\.0 +-4\.0 +0\.0 +1 +1) +4000&$',
                      lambda m:m[1]+f'{depth*100:10d}&', deck)
    assert (a,b,c)==(1,9,9)
    return deck, score_grid(hooks(HIST), 1., energy_top(beam), N)


def sphere_config(geo, seed):
    # Reuse only the baseline geometry template, not archived scored histories.
    template = sphere.AXIAL/'fluka/1230763'
    s = sphere.deck(template, geo, HIST)
    s = change_card(s, 230, seed)
    material_lines = [v for v in mat.deck('water230',230,seed,HIST).splitlines()
                      if v.startswith(('MATERIAL ', 'COMPOUND '))]
    s = re.sub(r'(?m)^(?:MATERIAL|COMPOUND) .*\n', '', s)
    s, n = re.subn(r'(?m)^ASSIGNMAT +PBONE +regTarg$', '\n'.join(material_lines)+'\n'+
                  f'{"ASSIGNMAT":<10}{"PWATER":>10}{"regTarg":>10}', s)
    assert n == 1 and len(material_lines)==2
    s = s.replace('Paper homogeneous bone 230 MeV proton beam','Water230 C/Cprime sphere; fresh seed')
    t = OUT/'sphere_hook_template'
    return s, sphere.hook(t, geo, HIST)


def fluka(folder, deck, src, histories, bins=None, spherical=False):
    folder.mkdir(parents=True, exist_ok=True)
    status = folder/'manifest.json'
    for name,text in (('lineage.inp',deck),('lineage.f',src)):
        f=folder/name
        if f.exists() and f.read_text()!=text:
            raise RuntimeError(f'Run inputs changed: {f}')
        if not f.exists():
            f.write_text(text)
    seed = int(re.search(r'(?m)^RANDOMIZ +1\.0 +(\d+)$', deck)[1])
    tags = ('PRIMARY_REMOVAL',) if bins is None else TAGS+('TRANSPORT_START','BIRTH_COHORT')
    if status.is_file():
        m=json.loads(status.read_text())
        assert m['histories']==histories and all(digest(folder/k)==v for k,v in m['files'].items())
        assert m['deck_sha256']==digest(folder/'lineage.inp') and m['hooks_sha256']==digest(folder/'lineage.f')
        assert m.get('seed',seed)==seed
        if bins is not None:
            assert digest(folder/'dose.csv')==m['dose_sha256']
        if 'seed' not in m:
            m['seed']=seed
            mat.write(status,m)
        return folder
    if not (folder/'lineage001.out').is_file():
        if any(folder.glob('fluka_*')):
            raise RuntimeError(f'FLUKA has an unfinished run directory: {folder}')
        print(f'START FLUKA {folder.relative_to(OUT)} ({histories} histories)',flush=True)
        env = dict(os.environ,FLUPRO=str(FLUKA),PATH=str(FLUKA/'bin')+os.pathsep+os.environ['PATH'])
        for stage, cmd in (('compile',['fff','lineage.f']),('link',['lfluka','-o','lineage_solver','lineage.o']),
                           ('run',['rfluka','-e',str(folder/'lineage_solver'),'-M','1','lineage'])):
            with (folder/f'{stage}.log').open('w') as f:
                subprocess.run([str(FLUKA/'bin'/cmd[0]),*cmd[1:]],cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    actual = re.search(r'Total number of primaries run:\s*(\d+)', (folder/'lineage001.out').read_text())
    assert actual and int(actual[1])==histories, folder
    files={f'lineage001_{tag}.csv': digest(folder/f'lineage001_{tag}.csv') for tag in tags}
    m=dict(seed=seed,histories=histories,deck_sha256=digest(folder/'lineage.inp'),hooks_sha256=digest(folder/'lineage.f'),files=files)
    if bins is not None:
        dose={k:binary_dose(folder/f'lineage001_fort.{u}',TALLY_NAMES[u],bins)*(25 if spherical else 1)
              for u,k in BINS.items()}
        assert all(np.isfinite(v).all() and np.min(v)>=0 for v in dose.values())
        np.testing.assert_allclose(sum(dose[k] for k in ('chart','backward','outside_chart','cutoff')),
                                   dose['primary101'],rtol=3e-7,atol=DOSE_TOL)
        np.testing.assert_allclose(dose['primary101']+dose['remaining_protons'],dose['all_protons'],rtol=3e-7,atol=DOSE_TOL)
        np.savetxt(folder/'dose.csv',np.column_stack(((np.arange(bins)+.5)*.01,*dose.values())),delimiter=',',comments='',
                   header=','.join(('depth_cm',*dose)))
        m['dose_sha256']=digest(folder/'dose.csv')
    mat.write(status,m)
    print(f'DONE FLUKA {folder.relative_to(OUT)}',flush=True)
    return folder


def calibrate(cap, pool):
    folder=OUT/f'cap{cap}'
    jobs=[]
    for i,e in enumerate(CAL[cap]):
        for r in (1,2):
            seed=7100000+cap*1000+i*100+r
            jobs.append(pool.submit(fluka,folder/'calibration'/str(e)/str(seed),*calibration_config(cap,e,seed),CAL_HIST))
    runs=[j.result() for j in jobs]
    scores=[np.genfromtxt(p/'lineage001_PRIMARY_REMOVAL.csv',delimiter=',',names=True) for p in runs]
    centers=(np.arange(CAL_BINS)+.5)*cap/CAL_BINS
    for a in scores:
        np.testing.assert_allclose(a['energy_mid_mev'],centers,rtol=0,atol=1e-10)
    L=sum(a['track_length_cm'] for a in scores)
    C=sum(a['inelastic_101_weighted'] for a in scores)
    U=sum(a['inelastic_101_count'] for a in scores)
    assert np.all(L>=0) and np.all(C>=0)
    np.testing.assert_allclose(C,U,atol=1e-10,rtol=0)
    # Pool path lengths and counts before dividing. A bin below the transport cutoff may be unsampled.
    edges=np.linspace(0,cap,51)
    ell=L.reshape(-1,20).sum(1)
    cnt=C.reshape(-1,20).sum(1)
    valid=ell>0
    assert valid.all() and np.all(cnt[edges[:-1]>=20]>=20), 'insufficient fresh sigma101 statistics'
    rate=cnt/ell
    fine_rate=np.interp(centers,(edges[1:]+edges[:-1])*.5,rate)
    dest=folder/'input'
    dest.mkdir(exist_ok=True)
    np.savetxt(dest/'sigma101_fine_0_to_cap.csv',np.column_stack((centers,L,C,np.divide(C,L,out=np.full_like(L,np.nan),where=L>0),fine_rate)),delimiter=',',comments='',
               header='energy_MeV,track_cm,weighted_101,raw_sigma101_cm_inverse,fitted_sigma101_cm_inverse')
    np.savetxt(dest/'sigma101_fit_bins.csv',np.column_stack((edges[:-1],edges[1:],ell,cnt,rate,np.sqrt(cnt)/ell)),
               delimiter=',',comments='',header='E_low_MeV,E_high_MeV,track_cm,weighted_101,sigma101_cm_inverse,SE_cm_inverse')
    result={}
    for top in sorted({energy_top(e) for e in BATCH[cap]}):
        faces=np.linspace(1.,top,N+1)
        fine_faces=np.linspace(0.,cap,CAL_BINS+1)
        overlap=np.maximum(0,np.minimum(faces[1:,None],fine_faces[None,1:])-
                             np.maximum(faces[:-1,None],fine_faces[None,:-1]))
        path=overlap*(L/(cap/CAL_BINS))[None,:]
        # Project the smoothed rate with the matching sampled paths, rather than averaging cross sections equally.
        mid=(faces[1:]+faces[:-1])*.5
        projected=np.divide(path@fine_rate,path.sum(1),out=np.interp(mid,centers,fine_rate),where=path.sum(1)>0)
        sigma=dest/f'primary_sigma101_gpu500_Emax{int(top)}_cm_inverse.txt'
        np.savetxt(sigma,projected,fmt='%.17g')
        result[top]=sigma
    mat.write(dest/'sigma101_manifest.json',dict(cap_MeV=cap,calibration_bins=CAL_BINS,calibration_beams_MeV=CAL[cap],FLUKA_histories=len(runs)*CAL_HIST,
        fits='fresh weighted ICODE 101 count / weighted physical arc length in pools of 20 sampling bins, then linear interpolation of bin-center rates',
        projection='Each 500-group rate is the ratio of fitted expected collisions to measured arc length, with partial energy-bin overlaps.',
        first_fine_bin_with_path_MeV=float(centers[np.flatnonzero(L>0)[0]]),
        low_edge='Below the first fit center: use the first fresh bin-pool rate; not a separate measurement below the FLUKA transport cutoff.',
        high_padding='The 250 MeV fit holds the last fresh rate in the unused 250–260 MeV grid padding.',
        gpu_tables={str(top):{'path':str(p.relative_to(OUT)),'sha256':digest(p)} for top,p in result.items()},
        calibration_run_manifests={str(p.relative_to(OUT)):digest(p/'manifest.json') for p in runs}))
    print(f'FITTED fresh 1000-bin sigma101 0–{cap} MeV',flush=True)
    return result


def fit_birth(folder, paths, cap, beam):
    set_energy(1.,energy_top(beam),N,source=True)
    labeled=[]
    for p in paths:
        rows, diag, _, track=lineage.read(p)
        keys=('gen_101_ambiguous','gen_101_continuation','stack_101_without_match','primary_restarts_after_101')
        assert all(diag[k]==0 for k in keys), (p,diag)
        labeled.append((rows,track[:,1]))
    rows=np.concatenate([r for r,_ in labeled]); L=sum(l for _,l in labeled)
    sel=(rows[:,3]>=joint.EMIN)&(rows[:,3]<joint.EDGES[-1])
    k,cut,ek,cov,births=joint.energy(rows[sel],L)
    folder.mkdir(parents=True,exist_ok=True)
    info=mat.write_birth_table(folder,ANGLES,k,cut,ek,cov,chart_width=2.,acceptance_half_width=1.)
    axis=np.genfromtxt(folder/'birth_axial_angle11.csv',delimiter=',',names=True)
    ix=abs(axis['energy_MeV']-beam)<=2.
    assert ix.any() and np.all(axis['transported_rate_per_cm'][ix]>0), 'empty incident band in newly fitted source'
    info.update(parent_beam_MeV=beam, fitted_direct_births=len(births), uv=[-1,1],
                source_run_manifests={str(p.relative_to(OUT)):digest(p/'manifest.json') for p in paths})
    mat.write(folder/'birth_manifest.json',info)
    return folder/'joint_source_angle11.bin'


def resolve(token):
    if not token.startswith('@path:'):
        return token
    sub=token[6:]
    return str(mat.EXTERNAL/sub[9:] if sub.startswith('BFPn_GPU/') else HERE/sub)


def stage_high():
    """Make only the energy-domain changes needed to run 280/320 on 500 groups."""
    folder=OUT/'high_energy_baseline'
    folder.mkdir(exist_ok=True)
    low_binary=Path(resolve(LOCKED['command'][0]))
    archive=low_binary.parent.parent/'source'
    source=folder/'source'
    shutil.copytree(archive,source,dirs_exist_ok=True)
    replacements={'include/config.hpp': [('LG = 259.0;', 'LG = 329.0;')],
                  'src/bfpm_solver.cu': [('grid.dg - .518','grid.dg - .658'),('grid.dg-.518','grid.dg-.658')]}
    for name,pairs in replacements.items():
        file=source/name
        s=file.read_text()
        for a,b in pairs:
            assert s.count(a)==1, (file,a)
            s=s.replace(a,b)
        file.write_text(s)
    with (folder/'build.log').open('w') as log:
        b=folder/'build'
        subprocess.run(['cmake','-S',str(HERE),'-B',str(b),f'-DSOURCE={source}',
                        '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                        '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'], stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(b),'--target','bfp_full_metric_solver','-j','3'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    data=folder/'data'
    data.mkdir(exist_ok=True)
    water=mat.inputs('water')
    c=1.+(np.arange(N)+.5)*.658
    xs=np.loadtxt(water/'cross_total.txt')
    xc=1.+(np.arange(len(xs))+.5)*.518
    np.savetxt(data/'cross_total.txt',np.interp(c,xc,xs),fmt='%.17g')
    raw=np.loadtxt(water/'data_cross.txt')
    oldx=1.+(np.arange(len(raw))+.5)*.518
    cols=[]
    for a in raw.T:
        q=np.interp(c,oldx,a)
        q[c>oldx[-1]]=np.median(a[a>0][-30:])
        cols.append(q)
    np.savetxt(data/'data_cross.txt',np.column_stack(cols),fmt='%.17g')
    low_stop=Path(resolve(LOCKED['command'][LOCKED['command'].index('--stopping-table')+1]))
    hi_stop=OLD330/'fluka/water330_GETLET/water330_PWATER_GETLET.csv'
    lo,hi=(np.loadtxt(x,delimiter=',',skiprows=1) for x in (low_stop,hi_stop))
    assert lo[-1,0]==260. and hi[-1,0]>=330
    stop=folder/'stopping.csv'
    np.savetxt(stop,np.vstack([lo,hi[hi[:,0]>260.]]),delimiter=',',fmt='%.17g',comments='',
               header=low_stop.read_text().splitlines()[0])
    mat.write(folder/'manifest.json',dict(energy_grid_MeV=[1,330],energy_groups=N,energy_width_MeV=.658,
          source_changes=replacements,stopping='Use the locked baseline S through 260 MeV; use the independently tabulated Water GETLET S above 260 MeV.',
          legacy_kernel_inputs='Resample baseline data_cross/cross_total; where these tables end, retain the last cross_total and the median of the last 30 positive angular input values. Same convention as the prior high-energy sweep. New sigma101 and matched birth inputs are measured anew.',
          known_limit='Fixed baseline ancillary angular/secondary loss inputs do not reach 330 MeV. The high-energy continuation is not a new FLUKA fit.'))
    return b/'bfp_full_metric_solver',data,stop


def gpu_run(folder, beam, depth, sigma, birth, high=None, geo=None):
    folder.mkdir(parents=True,exist_ok=True)
    cmd=[resolve(v) for v in LOCKED['command']]
    updates={'--energy':beam,'--time':depth,'--lx':depth,'--output-dir':folder}
    assert cmd[1]=='2000' and cmd[cmd.index('--ng')+1]=='500'
    assert all(cmd[cmd.index(x)+1]=='11' for x in ('--nmu','--nom'))
    assert '--eq15-straggling' in cmd and '--straggling-table' not in cmd
    opts={'BFPN_WATER230_PRIMARY_SIGMA101':str(sigma),'BFPN_JOINT_BIRTH_SOURCE':str(birth)}
    if high:
        binary,data,stop=high
        cmd[0]=str(binary)
        updates.update({'--data':data,'--stopping-table':stop})
    if geo:
        cmd[0]=str(sphere.OUT/'build/bfp_full_metric_solver')
        opts.update(BFPN_AB_GEOMETRY_SPHERE='1',BFPN_SPHERE_RADIUS='20',BFPN_SPHERE_PRIMARY_LOSS_ONCE='1',
                    BFPN_SPHERE_SOURCE_DEG=str(geo.source_angle_deg),BFPN_SPHERE_TILT_DEG=str(geo.tilt_deg))
    for k,v in updates.items():
        cmd[cmd.index(k)+1]=str(v)
    stop=Path(cmd[cmd.index('--stopping-table')+1])
    assert cmd[cmd.index('--lu')+1]==cmd[cmd.index('--lv')+1]=='2'
    assert np.loadtxt(sigma).shape==(N,)
    with birth.open('rb') as f:
        magic,n,nu,nv,*_=np.fromfile(f,dtype='<i4',count=6)
        assert (magic,n,nu,nv)==(812303,500,11,11)
    m=dict(command=cmd,environment=opts,baseline_lock_sha256=digest(LOCK),
           input_sha256={str(p):digest(p) for p in (sigma,birth,stop,Path(cmd[0]))},
           T='paper Eq. (27)',primary_elastic_jump=False,acceptance_uv=[-1,1],geometry=geo.metadata() if geo else 'cuboid')
    stat=folder/'complete.json'
    if stat.is_file() and json.loads(stat.read_text())==m:
        return folder
    if stat.is_file():
        raise RuntimeError(f'Completed run has another configuration: {folder}')
    mat.write(folder/'run_manifest.json',m)
    env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**opts}
    print(f'START GPU {folder.relative_to(OUT)}',flush=True)
    with (folder/'run.log').open('w') as f:
        subprocess.run(['stdbuf','-oL',*cmd],cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    text=(folder/'run.log').read_text()
    assert 'Step 2000, t =' in text and 'Solver completed.' in text
    c=np.genfromtxt(folder/'sigma101_coefficients.csv',delimiter=',',names=True)
    np.testing.assert_allclose(c['primary_loss'],np.loadtxt(sigma),atol=0,rtol=2e-14)
    assert not (folder/'primary_elastic_energy_ledger.csv').exists(), 'unexpected elastic jump scoring'
    mat.write(stat,m)
    print(f'DONE GPU {folder.relative_to(OUT)}',flush=True)
    return folder


def load_dose(folder, name):
    return np.genfromtxt(folder/name,delimiter=',',names=True)


def reference_scores(paths, depth):
    curves=[]
    bins_per_step=depth*100//STEPS
    assert bins_per_step*STEPS==depth*100
    x=(np.arange(STEPS)+.5)*depth/STEPS
    for path in paths:
        d=load_dose(path,'dose.csv')
        def avg(col):
            return col.reshape(STEPS,bins_per_step).mean(1)
        np.testing.assert_allclose(avg(d['depth_cm']),x,atol=2e-12,rtol=0)
        curves.append(np.column_stack((avg(d['beam_primary']),avg(d['beam_primary']+d['chart']))))
    return x,np.mean(curves,axis=0)


def score_rows(cap, label, x, g, f):
    # The depth is the distal face of the last midpoint bin.
    depth=float(x[-1]+.5*(x[-1]-x[-2]))
    for i,comp in enumerate(('Primary','Total')):
        a,b=g[:,i],f[:,i]
        peak=all(v.argmax()<len(x)-10 and v[-1]<.8*v.max() for v in (a,b))
        if not peak:
            print(f'WARNING no complete Bragg peak: {label} {comp}',flush=True)
        ga,fa=100*np.maximum(a,0)/a.max(),100*np.maximum(b,0)/b.max()
        def error(e):
            return float(np.mean(abs(e))),float(np.sqrt(np.mean(e**2)))
        mask=x<40
        mae,rmse=error(a-b)
        p,r=error(ga-fa) if peak else ('','')
        p40,r40=error((ga-fa)[mask]) if peak else ('','')
        yield dict(sigma_fit_max_MeV=cap,case=label,score=comp,depth_cm=round(depth,6),
                         BRAGG_peak_observed=peak,MAE_pp=p,RMSE_pp=r,first_40cm_MAE_pp=p40,first_40cm_RMSE_pp=r40,
                         MAE_MeV_per_cm=mae,RMSE_MeV_per_cm=rmse,
                         GPU_peak_depth_cm=float(x[a.argmax()]) if peak else '',FLUKA_peak_depth_cm=float(x[b.argmax()]) if peak else '',
                         raw_peak_bias_percent=100*(a.max()/b.max()-1) if peak else '')


def report_case(cap, label, folder, x, g, f, rows):
    from matplotlib import pyplot as plt
    folder.mkdir(parents=True,exist_ok=True)
    np.savetxt(folder/'idd.csv',np.column_stack((x,g[:,0],f[:,0],g[:,1],f[:,1])),delimiter=',',comments='',
               header='depth_cm,GPU_primary,FLUKA_primary,GPU_total,FLUKA_total')
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    new_rows=list(score_rows(cap,label,x,g,f))
    depth=new_rows[0]['depth_cm']
    fig.suptitle(f'{label} | fresh 0–{cap} MeV sigma101 | paper T(E), no jump | 2000 / 500 / 11×11')
    for i,(comp,metrics) in enumerate(zip(('Primary','Total'),new_rows)):
        a,b=g[:,i],f[:,i]
        ga,fa=100*np.maximum(a,0)/a.max(),100*np.maximum(b,0)/b.max()
        for ax,gc,fc,unit in ((axs[0,i],a,b,'MeV/cm per incident proton'),(axs[1,i],ga,fa,'% of own peak')):
            if ax is axs[1,i] and not metrics['BRAGG_peak_observed']:
                ax.text(.5,.5,'Bragg peak outside window',ha='center',transform=ax.transAxes)
                continue
            ax.plot(x,gc,label='GPU'); ax.plot(x,fc,'--',label='FLUKA')
            ax.set(title=comp,xlabel='Depth (cm)',ylabel=unit,xlim=(0,depth)); ax.grid(alpha=.2); ax.legend()
    fig.savefig(folder/'idd.pdf')
    plt.close(fig)
    rows.extend(new_rows)
    write_metrics(rows)
    print(f'SCORED {label} with fit to {cap} MeV',flush=True)


def write_metrics(rows):
    tmp=OUT/'metrics.tmp'
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    tmp.replace(OUT/'metrics.csv')


def archived_cuboid_rows():
    rows=[]
    for cap,beams in BATCH.items():
        for beam in beams:
            folder=OUT/f'cap{cap}'/f'water{beam}'
            assert (folder/'gpu/complete.json').is_file(), folder
            a=load_dose(folder/'analysis','idd.csv')
            x=a['depth_cm']
            depth=60 if beam>250 else 40
            np.testing.assert_allclose(x,(np.arange(STEPS)+.5)*depth/STEPS,rtol=0,atol=2e-11)
            g=np.column_stack((a['GPU_primary'],a['GPU_total']))
            f=np.column_stack((a['FLUKA_primary'],a['FLUKA_total']))
            assert np.isfinite(g).all() and np.isfinite(f).all(), folder
            rows.extend(score_rows(cap,f'Cuboid Water{beam}',x,g,f))
    return rows


def write_sphere_complete(rows):
    sphere_rows=[r for r in rows if r['case'].startswith('Sphere ')]
    assert len(sphere_rows)==4 and all(r['BRAGG_peak_observed'] for r in sphere_rows), sphere_rows
    products={}
    for name in ('radial','tilted5'):
        case=OUT/'sphere_water230'/name
        files=[case/'analysis'/v for v in ('idd.csv','idd.pdf')]
        files.append(case/'gpu'/'C'/'complete.json')
        refs=list((case/'fluka').glob('*/*/*/manifest.json'))
        assert len(refs)==4, case
        files.extend(refs)
        products[name]={str(p.relative_to(OUT)):digest(p) for p in files}
    mat.write(OUT/'sphere_complete.json',dict(state='complete',cases=products,metrics=sphere_rows))


def cuboid_stage(cap, sigmas, high, pool, rows):
    case_jobs={}
    for beam in BATCH[cap]:
        depth=60 if beam>250 else 40
        folder=OUT/f'cap{cap}'/f'water{beam}'
        pending={}
        for j,role in enumerate(('fit_birth','reference')):
            pending[role]=[]
            for replicate in (1,2):
                seed=7800000+cap*1000+beam*10+j*3+replicate
                cfg=cuboid_config(beam,seed,depth)
                pending[role].append(pool.submit(fluka,folder/'fluka'/role/str(seed),*cfg,HIST,depth*100))
        case_jobs[beam]=(depth,folder,pending)
    for beam,(depth,folder,pending) in case_jobs.items():
        sample=[f.result() for f in pending['fit_birth']]
        birth=fit_birth(folder/'input',sample,cap,beam)
        run=gpu_run(folder/'gpu',beam,depth,sigmas[energy_top(beam)],birth,high if beam>250 else None)
        x,f=reference_scores([a.result() for a in pending['reference']],depth)
        p=load_dose(run,'dose_components_audit.csv'); s=load_dose(run,'secondary_score_partition.csv')
        for d in (p,s):
            np.testing.assert_allclose(d['depth_cm']-depth/(2*STEPS),x,atol=2e-11,rtol=0)
        a=p['primary_continuous']; g=np.column_stack((a,a+s['secondary_continuous']))
        report_case(cap,f'Cuboid Water{beam}',folder/'analysis',x,g,f,rows)


def sphere_stage(sigma,pool,rows):
    folder=OUT/'sphere_water230'
    templ=OUT/'sphere_hook_template'
    templ.mkdir(exist_ok=True)
    (templ/'lineage.f').write_text(hooks(HIST))
    sphere.DENSITY=1.
    for i,(name,tilt) in enumerate((('radial',0),('tilted5',-5))):
        case=folder/name
        pending={}
        for j,role in enumerate(('fit_birth','reference')):
            pending[role]=[]
            for k,(side,geo) in enumerate((('C',SphereGeometry(20,10,tilt)),('Cprime',SphereGeometry(20,-10,-tilt)))):
                seed=8400001+i*100+j*10+k
                cfg=sphere_config(geo,seed)
                pending[role].append(pool.submit(fluka,case/'fluka'/role/side/str(seed),*cfg,HIST,4000,True))
        birth=fit_birth(case/'input',[f.result() for f in pending['fit_birth']],250,230)
        # Same equal weight and AB reflection convention as the earlier sphere baseline.
        # Each side has an independent FLUKA reference; the GPU AB curve is identical under reflection.
        geo=SphereGeometry(20,10,tilt)
        run=gpu_run(case/'gpu'/'C',230,geo.march_length,sigma,birth,geo=geo)
        g,_=sphere.remap(geo,sphere.continuous_planes(run),verify_native=False)
        x,f=reference_scores([a.result() for a in pending['reference']],40)
        report_case(250,f'Sphere Water230 C/Cprime {name} AB',case/'analysis',x,g,f,rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--after-calibration-pid',type=int)
    modes.add_argument('--sphere-only',action='store_true',help='resume sphere work using the archived 250 MeV fit and cuboid IDDs')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.sphere_only:
        rows=archived_cuboid_rows()
        write_metrics(rows)
        fit=OUT/'cap250'/'input'/'sigma101_manifest.json'
        data=json.loads(fit.read_text())
        entry=data['gpu_tables']['260.0']
        sigma=OUT/entry['path']
        assert data['cap_MeV']==250 and data['calibration_bins']==1000 and digest(sigma)==entry['sha256']
        print('Reused all 10 completed cuboid IDDs; resuming Water230 sphere only',flush=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            sphere_stage(sigma,pool,rows)
        write_sphere_complete(rows)
        (OUT/'complete').touch()
        print('QUEUE COMPLETE',flush=True)
        return
    if args.after_calibration_pid:
        import time
        while True:
            p=Path(f'/proc/{args.after_calibration_pid}/cmdline')
            try:
                live=b'calibrate(330,pool)' in p.read_bytes()
            except FileNotFoundError:
                live=False
            if not live:
                break
            time.sleep(5)
    rows=[]
    with ThreadPoolExecutor(max_workers=5) as fluka_pool, ThreadPoolExecutor(max_workers=1) as build:
        high=build.submit(stage_high)
        sigmas=calibrate(330,fluka_pool)
        cuboid_stage(330,sigmas,high.result(),fluka_pool,rows)
        sigmas=calibrate(250,fluka_pool)
        cuboid_stage(250,sigmas,None,fluka_pool,rows)
        sphere_stage(sigmas[260.],fluka_pool,rows)
    assert len(rows)==24
    write_sphere_complete(rows)
    (OUT/'complete').touch()
    print('QUEUE COMPLETE',flush=True)


if __name__=='__main__':
    main()
