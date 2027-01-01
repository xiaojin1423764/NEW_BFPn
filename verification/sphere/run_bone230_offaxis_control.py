#!/usr/bin/env python3
"""Isolate source-angle effects using the frozen Bone230 cuboid physics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np

from run_sphere import SphereGeometry
from run_bone230_ab_geometry_control import (DENSITY, FLAG, OLD, OUT as AXIAL,
    ROOT, SEEDS, X, logged, table, FLUKA, BINS, TALLY_NAMES, binary_dose, digest, write)
from spherical_scoring import ab_bin_fractions

OUT = AXIAL.with_name('bone230-offaxis-coordinate-control')
CASES = {'radial': SphereGeometry(20, 10, 0), 'tilted': SphereGeometry(20, 10, -5)}


def deck(folder, geo, histories):
    s = (folder/'lineage.inp').read_text()
    origin = geo.source[[1,2,0]] + np.array([0.,0.,20.])
    ex, ey, ez = geo.rotation[[1,2,0], :][:, [1,2,0]].T
    def field(v):
        return f'{v:10.7f}' if v >= 0 else f'{v:10.6f}'
    axes = 'BEAMAXES  ' + ''.join(map(field, (*ex,*ez)))
    pos = 'BEAMPOS   ' + ''.join(map(field, (*origin,0.,0.,0.)))
    s = re.sub(r'(?m)^BEAMPOS .*$', axes+'\n'+pos, s, count=1)
    corner = origin - 4*ex - 4*ey - ez
    s = s.replace('RPP channel -4 4 -4 4 -1 41',
                  'BOX channel '+' '.join(f'{v:.15g}' for v in (*corner,*(8*ex),*(8*ey),*(42*ez))))
    # USRBIN bins are in the laboratory AB frame and enclose the entire sphere.
    s = re.sub(r'(?m)^(USRBIN +10\.0 +DOSE +-[\d.]+) +4\.0 +4\.0',r'\1      20.0      20.0',s)
    s = s.replace('USRBIN          -4.0      -4.0','USRBIN         -20.0     -20.0')
    s = re.sub(r'(?m)^START +[\d.]+$', f'START     {histories:10.1f}', s, count=1)
    return s


def hook(folder, geo, histories):
    s = (folder/'lineage.f').read_text().replace('NHIST=200000',f'NHIST={histories}')
    c, h = geo.rotation[0,:2]
    def d(value):
        return f'{value:.11E}'.replace('E','D')
    # FLUKA x=world Y, y=world Z, z=world X. Map daughter directions
    # back to the local chart, leaving the original laboratory vectors in the export.
    s = s.replace('      INTEGER BGRP\n','      INTEGER BGRP\n      DOUBLE PRECISION LS, LY\n')
    s = s.replace('         IF (TKEFLK(NPFLKA).LT.0.001D0) THEN',f'''         LS={d(c)}*TZFLK(NPFLKA)
     &      +({d(-h)})*TXFLK(NPFLKA)
         LY={d(h)}*TZFLK(NPFLKA)
     &      +{d(c)}*TXFLK(NPFLKA)
         IF (TKEFLK(NPFLKA).LT.0.001D0) THEN''')
    s = s.replace('TZFLK(NPFLKA).LE.0D0','LS.LE.0D0')
    s = s.replace('ABS(TXFLK(NPFLKA)).GT.TZFLK(NPFLKA).OR.', 'ABS(LY).GT.LS.OR.')
    s = s.replace('ABS(TYFLK(NPFLKA)).GT.TZFLK(NPFLKA)', 'ABS(TYFLK(NPFLKA)).GT.LS')
    # Accumulate projected displacements using the same weight and energy overlap
    # as the physical arc-length estimator. They are diagnostics, not input tables.
    s = s.replace('      DOUBLE PRECISION ESTART, EEND, EHI, ELO, SEG, DE, EMIN, EMAX', '''      DOUBLE PRECISION ESTART, EEND, EHI, ELO, SEG, DE, EMIN, EMAX
      DOUBLE PRECISION LABLEN(NBIN), BEAMLEN(NBIN), DX, DS
      SAVE LABLEN, BEAMLEN
      DATA LABLEN /NBIN*0D0/, BEAMLEN /NBIN*0D0/''')
    s = s.replace("     &      'inelastic_101_count,inelastic_101_weighted'",'''     &      'inelastic_101_count,inelastic_101_weighted,' //
     &      'AB_displacement_cm,beam_displacement_cm' ''')
    s = s.replace('         IF (SEG .LE. 0.0D0) CYCLE',f'''         IF (SEG .LE. 0.0D0) CYCLE
         DX=ZTRACK(I)-ZTRACK(I-1)
         DS={d(c)}*DX
     &      +({d(-h)})*(XTRACK(I)-XTRACK(I-1))''')
    s = s.replace('     &            SEG*WTRACK*(EHI-ELO)/(ESTART-EEND)', '''     &            SEG*WTRACK*(EHI-ELO)/(ESTART-EEND)
               IF (EHI .GT. ELO) THEN
                  LABLEN(J)=LABLEN(J)+DX*WTRACK*(EHI-ELO)/
     &                      (ESTART-EEND)
                  BEAMLEN(J)=BEAMLEN(J)+DS*WTRACK*(EHI-ELO)/
     &                       (ESTART-EEND)
               END IF''')
    s = s.replace('     &         TRACKLEN(IBIN) = TRACKLEN(IBIN) + SEG*WTRACK','''     &         THEN
               TRACKLEN(IBIN) = TRACKLEN(IBIN) + SEG*WTRACK
               LABLEN(IBIN) = LABLEN(IBIN) + DX*WTRACK
               BEAMLEN(IBIN) = BEAMLEN(IBIN) + DS*WTRACK
            END IF''')
    s = s.replace("     &         'I12,A,I12,A,ES20.12)')", "     &         'I12,A,I12,A,ES20.12,2(A,ES20.12))')")
    s = s.replace('     &         ELASTIC100(I), \',\', INEL101(I), \',\', INELW(I)', '''     &         ELASTIC100(I), ',', INEL101(I), ',', INELW(I),
     &         ',', LABLEN(I), ',', BEAMLEN(I)''')
    return s


def fluka(root, geo, seed, histories):
    if (root/'status.json').exists():
        status=json.loads((root/'status.json').read_text())
        if (status['state']=='complete' and status['histories']==histories
                and status['seed']==seed and status['geometry']==geo.metadata()):
            return
    root.mkdir(parents=True)
    base = AXIAL/'fluka'/str(seed)
    (root/'lineage.inp').write_text(deck(base,geo,histories))
    source = hook(base,geo,histories)
    assert all(len(row)<=72 for row in source.splitlines() if 'D0' in row or 'D-0' in row or 'D+0' in row)
    (root/'lineage.f').write_text(source)
    env = {**os.environ,'FLUPRO':str(FLUKA),'PATH':str(FLUKA/'bin')+os.pathsep+os.environ.get('PATH','')}
    write(root/'status.json',dict(state='running',histories=histories,seed=seed,geometry=geo.metadata()))
    for args in (('fff','lineage.f'),('lfluka','-o','lineage_solver','lineage.o'),
                 ('rfluka','-e',str(root/'lineage_solver'),'-M','1','lineage')):
        logged([str(FLUKA/'bin'/args[0]),*args[1:]],root,'run.log',env)
    assert 'Total CPU time used to follow all primary particles' in (root/'lineage001.out').read_text()
    scores={k:DENSITY*(1600/64)*binary_dose(root/f'lineage001_fort.{unit}',TALLY_NAMES[unit])
            for unit,k in BINS.items()}
    np.testing.assert_allclose(sum(scores[k] for k in ('chart','backward','outside_chart','cutoff')),
                               scores['primary101'],rtol=3e-7,atol=2e-8)
    np.savetxt(root/'idd.csv',np.column_stack([X,*[v.reshape(2000,2).mean(1) for v in scores.values()]]),
               delimiter=',',comments='',header='depth_cm,'+','.join(scores))
    write(root/'status.json',dict(state='complete',histories=histories,seed=seed,geometry=geo.metadata()))


def build(root):
    source = root/'source'
    shutil.copytree(AXIAL/'cuda/source',source,dirs_exist_ok=True)
    p = source/'src/bfpm_solver.cu'
    s = p.read_text()
    mark = ('        auto diagnostics_start = Clock::now();\n'
            '        double idd = computeIntegratedDepthDose();')
    assert s.count(mark)==1
    p.write_text(s.replace(mark,'        if (std::getenv("'+FLAG+'")) saveSphereDose(t+grid.dt);\n'+mark))
    folder=root/'build'
    logged(['cmake','-S',str(ROOT/'verification/figure9'),'-B',str(folder),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],root,'build.log')
    logged(['cmake','--build',str(folder),'--target','bfp_full_metric_solver','-j','4'],root,'build.log')
    return folder/'bfp_full_metric_solver'


def remap(geo, planes, verify_native=True):
    edges=np.linspace(0,40,2001)
    ds=geo.march_length/2000
    y,index=np.unique(planes['y_cm'],return_inverse=True)
    step=np.rint(planes['s_cm']/ds).astype(int)-1
    np.testing.assert_allclose(planes['s_cm'],ds*(step+1),rtol=0,atol=4e-10)
    iy=y.size
    data=np.stack([np.bincount(step*iy+index,weights=planes[key],minlength=2000*iy).reshape(2000,iy)
                   for key in ('primary_area_dose','total_area_dose')],axis=-1)*DENSITY
    local=data.sum(axis=1)
    if verify_native and geo.tilt_deg==0:
        audit=table(AXIAL/'gpu/sphere/dose_components_audit.csv')
        secondary=table(AXIAL/'gpu/sphere/secondary_score_partition.csv')
        ref=DENSITY*np.column_stack([audit['primary_continuous'],audit['primary_continuous']+secondary['secondary_continuous']])
        np.testing.assert_allclose(local,ref,atol=3e-9,rtol=3e-10)
    lab=sum((ab_bin_fractions(geo,i*ds,(i+1)*ds,y,8/14,edges).T@data[i])*(ds/.02)
            for i in range(2000))
    np.testing.assert_allclose(lab.sum(axis=0)*.02,local.sum(axis=0)*ds,atol=2e-9,rtol=0)
    return lab,local


def continuous_planes(root):
    """Reconstruct primary-continuous + secondary-continuous from audited planes."""
    primary_full=table(root/'sphere_dose_planes.csv')
    primary_cont=table(root/'sphere_dose_primary_loss_once_planes.csv')
    for key in ('s_cm','y_cm','z_cm'):
        np.testing.assert_array_equal(primary_full[key],primary_cont[key])
    # The loss-once file stores primary material dose + secondary continuous dose
    # in its second column. Subtract primary material and add primary continuous
    # to match the cuboid baseline's continuous + continuous total definition.
    secondary_cont=primary_cont['total_area_dose']-primary_full['primary_area_dose']
    total_cont=primary_cont['primary_area_dose']+secondary_cont
    path=root/'sphere_dose_matched_continuous_planes.csv'
    np.savetxt(path,np.column_stack([primary_cont['s_cm'],primary_cont['y_cm'],primary_cont['z_cm'],
        primary_cont['primary_area_dose'],total_cont]),delimiter=',',comments='',fmt='%.17g',
        header='s_cm,y_cm,z_cm,primary_area_dose,total_area_dose')
    return table(path)


def gpu(root, geo, binary):
    root.mkdir(parents=True,exist_ok=True)
    m=json.loads((OLD/'run_manifest.json').read_text())
    assert all(digest(Path(f))==v for f,v in m['inputs'].items())
    cmd=[str(binary),*m['command'][1:]]
    for flag,v in (('--time',geo.march_length),('--lx',geo.march_length),('--output-dir',root)):
        cmd[cmd.index(flag)+1]=str(v)
    opts={**m['environment'],FLAG:'1','BFPN_SPHERE_RADIUS':'20',
          'BFPN_SPHERE_SOURCE_DEG':str(geo.source_angle_deg),'BFPN_SPHERE_TILT_DEG':str(geo.tilt_deg),
          'BFPN_SPHERE_PRIMARY_LOSS_ONCE':'1'}
    env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**opts}
    write(root/'manifest.json',dict(command=cmd,environment=opts,geometry=geo.metadata(),binary_sha256=digest(binary)))
    logged(['stdbuf','-oL',*cmd],root,'run.log',env)
    for name in ('sigma101_coefficients.csv','stopping_faces_audit.csv','straggling_audit.csv'):
        np.testing.assert_array_equal(table(root/name),table(OLD/name))
    score, local = remap(geo,continuous_planes(root))
    np.savetxt(root/'idd_AB.csv',np.column_stack([X,score]),delimiter=',',comments='',header='depth_cm,primary,total')
    np.savetxt(root/'idd_beam.csv',np.column_stack([geo.march_length/40*X,local]),delimiter=',',comments='',header='depth_cm,primary,total')
    write(root/'status.json',dict(state='complete',steps=2000))


def summarize(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics={}
    fig, axes=plt.subplots(2,2,figsize=(13,7),sharex=True,layout='constrained')
    for row,(name,geo) in enumerate(CASES.items()):
        sources=[root/'fluka'/name/str(seed) for seed in SEEDS]
        refs=[table(p/'idd.csv') for p in sources]
        r=np.mean([[a['beam_primary'],a['beam_primary']+a['chart']] for a in refs],axis=0)
        paths=[table(p/'lineage001_PRIMARY_REMOVAL.csv') for p in sources]
        rates=[]
        for lo,hi in ((200,235),(100,200),(20,100)):
            sel=(paths[0]['energy_mid_mev']>=lo)&(paths[0]['energy_mid_mev']<hi)
            names=('track_length_cm','beam_displacement_cm','AB_displacement_cm','inelastic_101_weighted')
            ell,s,x,count=(sum(p[k][sel].sum() for p in paths) for k in names)
            rates.append(dict(energy_MeV=[lo,hi],physical_rate_cm_inverse=count/ell,
                              per_beam_depth_rate_cm_inverse=count/s,per_AB_depth_rate_cm_inverse=count/x,
                              beam_depth_per_physical_path=s/ell,AB_depth_per_physical_path=x/ell))
        target=table(root/'gpu'/name/'idd_AB.csv')
        metrics[name]={'path_estimators':rates}
        for col,k in enumerate(('primary','total')):
            g,f=target[k],r[col]
            gn,fn=np.maximum(g,0)/g.max(),np.maximum(f,0)/f.max()
            d=100*(gn-fn)
            metrics[name][k]=dict(peak_bias_percent=100*(g.max()/f.max()-1),regions={
                f'0_{hi}':dict(mae_pp=float(abs(d[X<hi]).mean()),rmse_pp=float(np.sqrt(np.mean(d[X<hi]**2))))
                for hi in (6,18,40)})
            a=axes[row,col]
            a.plot(X,gn,label='GPU');a.plot(X,fn,'k--',label='FLUKA')
            a.set(title=f'C {name} / {k}',xlim=(0,40),xlabel='AB depth (cm)',ylabel='Peak-normalized IDD')
            a.legend();a.grid(alpha=.2)
    fig.savefig(root/'bone230_offaxis_idd.pdf')
    write(root/'metrics.json',metrics)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--smoke',action='store_true',help='only validate one FLUKA deck and its hooks')
    p.add_argument('--resume',action='store_true',help='reuse completed FLUKA and a built coordinate-control solver')
    a=p.parse_args();root=a.output.resolve();root.mkdir(parents=True,exist_ok=a.resume)
    status=root/'status.json'
    try:
        if a.smoke:
            fluka(root/'fluka',CASES['radial'],SEEDS[0],200)
        else:
            write(status,dict(state='building_and_fluka'))
            with ThreadPoolExecutor(4) as pool:
                jobs=[pool.submit(fluka,root/'fluka'/name/str(seed),geo,seed,200000)
                      for name,geo in CASES.items() for seed in SEEDS]
                binary=root/'build/bfp_full_metric_solver'
                if not (a.resume and binary.is_file()):
                    binary=build(root)
                for name,geo in CASES.items():
                    write(status,dict(state='gpu_'+name))
                    run=root/'gpu'/name
                    if not (a.resume and (run/'status.json').is_file()):
                        gpu(run,geo,binary)
                for job in jobs:
                    job.result()
            summarize(root)
        write(status,dict(state='complete'))
    except Exception as e:
        write(status,dict(state='failed',error=repr(e)))
        raise


if __name__=='__main__':
    main()
