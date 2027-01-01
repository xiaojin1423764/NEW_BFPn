#!/usr/bin/env python3
"""Run Bone230 C/Cprime 5-degree pair with the frozen coordinate-control solver."""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_bone230_offaxis_control as base
from run_sphere import SphereGeometry

OUT=base.OUT/'tilted-pair-angle11'
GEOMS={'C':SphereGeometry(20,10,-5),'Cprime':SphereGeometry(20,-10,5)}
SEED_RUNS=[(side,g,seed) for side,g in GEOMS.items() for seed in base.SEEDS]

def run_gpu(side,geo,template):
    root=OUT/'gpu'/side
    root.mkdir(parents=True,exist_ok=True)
    m=json.loads(template.read_text())
    cmd=m['command'][:]
    cmd[cmd.index('--output-dir')+1]=str(root)
    env={**os.environ,**m['environment'],
         'BFPN_SPHERE_SOURCE_DEG':str(geo.source_angle_deg),
         'BFPN_SPHERE_TILT_DEG':str(geo.tilt_deg),
         'BFPN_SPHERE_PRIMARY_LOSS_ONCE':'1'}
    base.write(root/'manifest.json',dict(command=cmd,environment={k:v for k,v in env.items() if k.startswith('BFPN_')},
        geometry=geo.metadata(),solver_template=str(template),solver_template_sha256=base.digest(template),
        statement='same binary and physics/grid as gpu/radial and gpu/tilted in offaxis-coordinate-control'))
    base.logged(cmd,root,'run.log',env)
    planes=base.continuous_planes(root)
    lab,local=base.remap(geo,planes,verify_native=False)
    np.savetxt(root/'idd_AB.csv',np.column_stack([base.X,lab]),delimiter=',',comments='',header='AB_depth_cm,primary,total')
    np.savetxt(root/'idd_beam.csv',np.column_stack([geo.march_length/40*base.X,local]),delimiter=',',comments='',header='beam_depth_cm,primary,total')
    base.write(root/'status.json',dict(state='complete',case=side,steps=2000,angles='11x11',geometry=geo.metadata()))
    print('GPU complete',side,flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    template=base.OUT/'gpu/tilted/manifest.json'
    if not template.is_file(): raise FileNotFoundError(template)
    # Fresh, direction-resolved FLUKA 101-primary + chart-secondary reference.
    with ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(base.fluka,OUT/'fluka'/side/str(seed),geo,seed,200000) for side,geo,seed in SEED_RUNS]
        for f in fs:f.result()
    for side,geo in GEOMS.items():
        status=OUT/'gpu'/side/'status.json'
        if not status.is_file() or json.loads(status.read_text()).get('state')!='complete':
            run_gpu(side,geo,template)
    gpu=np.mean([np.column_stack([np.genfromtxt(OUT/'gpu'/side/'idd_AB.csv',delimiter=',',names=True)[k] for k in ('primary','total')])
                 for side in GEOMS],axis=0)
    refs=[]
    for side in GEOMS:
        rs=[]
        for seed in base.SEEDS:
            d=base.table(OUT/'fluka'/side/str(seed)/'idd.csv')
            rs.append(np.column_stack([d['beam_primary'],d['beam_primary']+d['chart']]))
        refs.append(np.mean(rs,axis=0))
    fluka=np.mean(refs,axis=0)
    depth=base.X
    metric={}
    for j,k in enumerate(('primary','total')):
        gn=gpu[:,j]/gpu[:,j].max(); fn=fluka[:,j]/fluka[:,j].max()
        delta=100*(gn-fn)
        metric[k]={
          'gpu_peak':float(gpu[:,j].max()),'fluka_peak':float(fluka[:,j].max()),
          'peak_bias_percent':float(100*(gpu[:,j].max()/fluka[:,j].max()-1)),
          'regions':{str(h):{'mae_pp':float(np.mean(abs(delta[depth<h]))),'rmse_pp':float(np.sqrt(np.mean(delta[depth<h]**2)))} for h in (18,40)}
        }
    base.write(OUT/'metrics.json',metric)
    np.savetxt(OUT/'idd_pair_angle11.csv',np.column_stack([depth,*gpu.T,*fluka.T]),delimiter=',',comments='',
        header='AB_depth_cm,GPU_primary,GPU_total,FLUKA_BEAMPART_primary,FLUKA_BEAMPART_primary_plus_matched_chart')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
    fig.suptitle('Bone230 sphere | equal C/C′ beams, each tilted 5° toward AB\n2000 × 14 × 14 × 500, 11 × 11 angles; same solver as C-radial comparison',fontsize=13)
    for j,k in enumerate(('primary','total')):
        a=axs[0,j]
        a.plot(depth,gpu[:,j],label='GPU pair mean',color='#1764aa',lw=1.8)
        a.plot(depth,fluka[:,j],label='FLUKA primary + matched 101-source secondary',color='#222',ls='--',lw=1.3)
        a.set(title=f'{k.capitalize()} · absolute',xlabel='AB depth (cm)',ylabel='IDD (MeV/cm per incident proton)',xlim=(0,40));a.grid(alpha=.22);a.legend(frameon=False)
        b=axs[1,j]
        b.plot(depth,100*gpu[:,j]/gpu[:,j].max(),label='GPU',color='#1764aa',lw=1.8)
        b.plot(depth,100*fluka[:,j]/fluka[:,j].max(),label='FLUKA',color='#222',ls='--',lw=1.3)
        b.set(title=f'{k.capitalize()} · each curve peak-normalized',xlabel='AB depth (cm)',ylabel='Percent of own peak',xlim=(0,40),ylim=(-1,105));b.grid(alpha=.22);b.legend(frameon=False)
    path=OUT/'bone230_tilted_dual_angle11_AB_idd.pdf';fig.savefig(path);fig.savefig(path.with_suffix('.png'),dpi=160)
    print(json.dumps(metric,indent=2));print(path)
if __name__=='__main__':main()
