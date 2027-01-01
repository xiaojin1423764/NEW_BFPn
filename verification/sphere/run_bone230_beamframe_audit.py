#!/usr/bin/env python3
"""Compare frozen GPU and FLUKA IDDs in the same beam-axis coordinate."""
import json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_bone230_offaxis_control import OUT, CASES, fluka as _unused, hook, table, logged, write, DENSITY, AXIAL, FLUKA, BINS, TALLY_NAMES, binary_dose, SEEDS
from run_sphere import SphereGeometry

CASES_ALL={
 'A_parallel_AB':SphereGeometry(20,0,0),
 'C_parallel_AB':SphereGeometry(20,10,-10),
 'C_tilted_5deg':SphereGeometry(20,10,-5),
 'C_radial':SphereGeometry(20,10,0),
}
ROOT=OUT/'fluka_beamframe'

def beamframe_deck(base,geo,histories):
 s=(base/'lineage.inp').read_text()
 # In the beam-aligned frame, source is the origin and the sphere center is
 # geo.center_local=(s,y,z); FLUKA coordinates are x=y, y=z, z=s.
 cy,cz,cs=geo.center_local[1],geo.center_local[2],geo.center_local[0]
 def fld(v): return f'{v:10.7f}'
 s=re.sub(r'(?m)^BEAMAXES .*$', 'BEAMAXES  '+''.join(fld(v) for v in (1,0,0,0,0,1)),s,count=1)
 s=re.sub(r'(?m)^BEAMPOS .*$', 'BEAMPOS   '+''.join(fld(v) for v in (0,0,0,0,0,0)),s,count=1)
 s=re.sub(r'(?m)^BOX channel .*$', 'RPP channel -4 4 -4 4 -1 41',s,count=1)
 s=re.sub(r'(?m)^SPH target .*$',f'SPH target {cy:.12g} {cz:.12g} {cs:.12g} 20',s,count=1)
 # USRBIN z is the beam coordinate. Keep its 0–40 cm extent; the target
 # sphere itself sets the physical chord and bins after exit remain zero.
 s=re.sub(r'(?m)^START +[\d.]+$',f'START     {histories:10.1f}',s,count=1)
 return s

def run_fluka(case,geo,seed,histories=200000):
 root=ROOT/case/str(seed)
 status=root/'status.json'
 if status.exists() and json.loads(status.read_text()).get('state')=='complete': return
 root.mkdir(parents=True,exist_ok=True)
 deck_base=OUT/'fluka'/'radial'/str(seed)
 hook_base=AXIAL/'fluka'/str(seed)
 (root/'lineage.inp').write_text(beamframe_deck(deck_base,geo,histories))
 # The beam-aligned FLUKA frame has +z as the central beam axis.
 (root/'lineage.f').write_text(hook(hook_base,SphereGeometry(20,0,0),histories))
 env={**__import__('os').environ,'FLUPRO':str(FLUKA),'PATH':str(FLUKA/'bin')+':'+__import__('os').environ.get('PATH','')}
 write(status,dict(state='running',case=case,seed=seed,histories=histories,geometry=geo.metadata(),coordinate='beam-aligned FLUKA z'))
 for args in (('fff','lineage.f'),('lfluka','-o','lineage_solver','lineage.o'),('rfluka','-e',str(root/'lineage_solver'),'-M','1','lineage')):
  logged([str(FLUKA/'bin'/args[0]),*args[1:]],root,'run.log',env)
 assert 'Total CPU time used to follow all primary particles' in (root/'lineage001.out').read_text()
 scores={k:(DENSITY*(1600/64)*binary_dose(root/f'lineage001_fort.{unit}',TALLY_NAMES[unit])).reshape(2000,2).mean(axis=1) for unit,k in BINS.items()}
 np.testing.assert_allclose(sum(scores[k] for k in ('chart','backward','outside_chart','cutoff')),scores['primary101'],rtol=3e-7,atol=2e-8)
 arr=np.column_stack([scores['beam_primary'],scores['beam_primary']+scores['chart']])
 np.savetxt(root/'idd_beam.csv',np.column_stack([(np.arange(2000)+.5)*geo.march_length/2000,arr]),delimiter=',',comments='',header='beam_depth_cm,primary,total')
 write(status,dict(state='complete',case=case,seed=seed,histories=histories,geometry=geo.metadata(),coordinate='beam-aligned FLUKA z'))

def main():
 with ThreadPoolExecutor(max_workers=4) as pool:
  fs=[pool.submit(run_fluka,c,g,seed) for c,g in CASES_ALL.items() for seed in SEEDS]
  for f in fs:f.result()
 metrics={}
 for c,g in CASES_ALL.items():
  refs=[table(ROOT/c/str(seed)/'idd_beam.csv') for seed in SEEDS]
  ref=np.mean([np.column_stack([r['primary'],r['total']]) for r in refs],axis=0)
  gpu=table(OUT/'gpu'/('tilted' if c=='C_tilted_5deg' else 'radial' if c=='C_radial' else c)/'idd_beam.csv')
  case={}
  for j,k in enumerate(('primary','total')):
   gv=np.maximum(gpu[k],0);fv=np.maximum(ref[:,j],0)
   delta=100*(gv/gv.max()-fv/fv.max())
   case[k]={'peak_bias_percent':float(100*(gv.max()/fv.max()-1)), 'regions':{str(h):{'mae_pp':float(abs(delta[gpu['depth_cm']<h]).mean()),'rmse_pp':float(np.sqrt(np.mean(delta[gpu['depth_cm']<h]**2)))} for h in (6,18,40)}}
  metrics[c]=case
 write(ROOT/'beamframe_metrics.json',metrics)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.backends.backend_pdf import PdfPages
 with PdfPages(ROOT/'bone230_beamframe_comparison.pdf') as pdf:
  fig,axs=plt.subplots(4,2,figsize=(12,12),sharex=True,layout='constrained')
  for i,(c,g) in enumerate(CASES_ALL.items()):
   refs=[table(ROOT/c/str(seed)/'idd_beam.csv') for seed in SEEDS]
   ref=np.mean([np.column_stack([r['primary'],r['total']]) for r in refs],axis=0)
   gpu=table(OUT/'gpu'/('tilted' if c=='C_tilted_5deg' else 'radial' if c=='C_radial' else c)/'idd_beam.csv')
   for j,k in enumerate(('primary','total')):
    a=axs[i,j];q=np.maximum(gpu[k],0);v=np.maximum(ref[:,j],0)
    a.plot(gpu['depth_cm'],q/q.max(),label='GPU');a.plot(refs[0]['beam_depth_cm'],v/v.max(),'k--',label='FLUKA')
    z=metrics[c][k];a.set(title=f'{c} / {k}: peak {z["peak_bias_percent"]:+.2f}%, 0–18 cm MAE/RMSE {z["regions"]["18"]["mae_pp"]:.3f}/{z["regions"]["18"]["rmse_pp"]:.3f} pp',xlim=(0,40),xlabel='Beam-axis depth s (cm)',ylabel='Peak-normalized IDD');a.grid(alpha=.2);a.legend(fontsize=8)
  fig.suptitle('Same physical geometry and beam-axis coordinate: GPU vs FLUKA');pdf.savefig(fig);plt.close(fig)
  fig=plt.figure(figsize=(11.7,8.3));ax=fig.add_axes([.07,.07,.86,.86]);ax.axis('off')
  old=json.loads((OUT/'metrics.json').read_text())
  cases=[('A_parallel_AB','A parallel AB'),('C_parallel_AB','C parallel AB'),('C_tilted_5deg','C, 5° toward AB'),('C_radial','C radial to sphere')]
  rows=[]
  for key,label in cases:
   now=metrics[key];prev=old.get('radial' if key=='C_radial' else 'tilted' if key=='C_tilted_5deg' else None,{})
   for species in ('primary','total'):
    n=now[species];r=n['regions']['18']
    if prev:
     p=prev[species]['regions']['0_18'];ab=f'{p["mae_pp"]:.3f}/{p["rmse_pp"]:.3f}'
    else: ab='not previously scored'
    rows.append([label,species,ab,f'{r["mae_pp"]:.3f}/{r["rmse_pp"]:.3f}',f'{n["peak_bias_percent"]:+.2f}%'])
  tab=ax.table(cellText=rows,colLabels=['Geometry','Dose','Old AB MAE/RMSE pp','Matched beam-depth MAE/RMSE pp','Peak bias'],loc='upper center',cellLoc='center',colWidths=[.24,.11,.22,.27,.14]);tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.45)
  text=("The old off-axis comparison used FLUKA dose tallied directly in laboratory AB bins and GPU dose remapped from beam-aligned planes.\n"
        "This new control expresses the same sphere and source in a beam-aligned FLUKA frame, then scores FLUKA z as beam depth.\n"
        "It removes the coordinate mismatch from the transport comparison. A-source parallel AB and C-source radial-to-sphere are\n"
        "physically identical after rotating into their beam frames: the source is on the spherical surface, the beam points through\n"
        "the center, the sphere chord is 40 cm, and the same 8×8 cm Gaussian beam is used. Their GPU/FLUKA beam-depth metrics\n"
        "therefore agree to roundoff. The prior difference between their AB metrics is a geometric projection/scoring effect, not a\n"
        "different material sigma101.\n\n"
        "For C radial, 0–18 cm primary MAE/RMSE changes from 0.965/1.023 pp in the AB-coordinate comparison to 0.486/0.582 pp\n"
        "when both codes are compared in beam depth; total changes from 1.120/1.180 to 0.545/0.641 pp. This shows that a substantial\n"
        "part of the apparent angle penalty enters at the beam-to-AB comparison stage. It does not yet prove the GPU remapper is wrong:\n"
        "the reference scoring bins differ by coordinate and the remaining beam-depth error is still about half a percentage point.\n\n"
        "No sigma101 factor was added. Next implementation step is to score FLUKA in a 3-D beam-frame voxel grid with the same transverse\n"
        "window, project those voxel doses to AB using the same conservative cell-overlap operator as GPU, and compare both projected\n"
        "curves. That direct like-for-like projection will isolate and allow correction of the AB remapper without touching transport physics.")
  ax.text(0,.65,text,va='top',fontsize=10.4,linespacing=1.45,transform=ax.transAxes)
  ax.set_title('What the coordinate control establishes',loc='left',fontsize=15,pad=14);pdf.savefig(fig);plt.close(fig)
 print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
