#!/usr/bin/env python3
"""Compare full Water230 run with the integral-dose convention used by material cases."""
from pathlib import Path
import json,hashlib,csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_sigma101_material_cases import WORK,REFERENCE,DENSITY,readcsv,material
from compare_water230_joint_grid_dose import fluka as fluka230

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'results/water230-full-sigma101-20261227/angle11/gpu'
OUT=RUN.parent/'analysis'
X=(np.arange(2000)+.5)*.02

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(y):return np.maximum(y,0)/np.max(y)
def err(y,r):
 d=y-r
 return {'mae':float(np.mean(abs(d))),'rmse':float(np.sqrt(np.mean(d*d)))}
def material_refs(case):
 fs=[readcsv(WORK/'fluka/reference'/case/str(s)/'dose.csv') for s in REFERENCE[case]]
 weights=[json.loads((WORK/'fluka/reference'/case/str(s)/'status.json').read_text())['histories'] for s in REFERENCE[case]]
 def avg(k):return np.average([f[k].reshape(-1,2).mean(1) for f in fs],axis=0,weights=weights)
 p=avg('beam_primary');return p,p+avg('chart')
def main():
 manifest=json.loads((RUN/'run_manifest.json').read_text())
 log=(RUN/'run.log').read_text();assert 'Step 2000, t = 40/40' in log
 d=np.genfromtxt(RUN/'dose_components_audit.csv',names=True,delimiter=',')
 s=np.genfromtxt(RUN/'secondary_score_partition.csv',names=True,delimiter=',')
 assert len(d)==len(s)==2000
 np.testing.assert_allclose(d['depth_cm']-.01,X,atol=2e-11,rtol=0)
 np.testing.assert_allclose(d['secondary_material'],s['secondary_material'],rtol=2e-13,atol=2e-13)
 curves={};refs={}
 for case in ('water100','bone100','bone230'):
  if case=='water100': path=ROOT/'results/water100-paper-T-20261227/angle11/gpu'
  else:path=WORK/case/'angle11/full'
  p=np.genfromtxt(path/'dose_components_audit.csv',names=True,delimiter=',')
  sec=np.genfromtxt(path/'secondary_score_partition.csv',names=True,delimiter=',')
  den=DENSITY[material(case)]
  prim=den*p['primary_continuous']; total=prim+den*sec['secondary_continuous']
  fp,ft=material_refs(case)
  curves[case]={'primary':prim,'total':total};refs[case]={'primary':fp,'total':ft}
 prim=d['primary_continuous'];total=prim+s['secondary_continuous']
 fl,_=fluka230();fp=fl['beam_primary'].mean(0);ft=fl['matched'].mean(0)
 curves['water230']={'primary':prim,'total':total};refs['water230']={'primary':fp,'total':ft}
 metrics={}
 for case in curves:
  metrics[case]={}
  for part in ('primary','total'):
   y=curves[case][part];r=refs[case][part];e=err(100*norm(y),100*norm(r))
   metrics[case][part]={'each_peak_normalized_percentage_points':e,'absolute_MeV_per_cm':err(y,r),
    'gpu_peak_MeV_per_cm':float(max(y)),'FLUKA_peak_MeV_per_cm':float(max(r)),
    'peak_bias_percent':float(100*(max(y)/max(r)-1))}
 OUT.mkdir(parents=True,exist_ok=True)
 cols=[X,fp,prim,ft,total,s['secondary_continuous']]
 np.savetxt(OUT/'water230_11x11_full_sigma101_paper_T_matched_integral_idd.csv',np.column_stack(cols),delimiter=',',comments='',header='depth_cm,FLUKA_primary,GPU_primary_continuous,FLUKA_primary_plus_matched_secondary,GPU_primary_plus_secondary_continuous,GPU_secondary_continuous')
 meta={'dose_convention':'Same as report_sigma101_material_cases.py: primary = density*primary_continuous; total = primary + density*secondary_continuous. This is the matched integral convention used for Water100/Bone100/Bone230 comparison; catastrophic-loss material columns are excluded.',
 'run':str(RUN.resolve()),'grid':'11x11','T':'paper Eq.27','elastic_jump':'disabled',
 'sigma101_sha256':manifest['sigma101_sha256'],'joint_source_sha256':manifest['joint_source_sha256'],
 'joint_source_manifest':str((Path(manifest['environment']['BFPN_JOINT_BIRTH_SOURCE']).parent/'joint_source_manifest.json')),
 'metrics':metrics}
 (OUT/'water230_11x11_full_sigma101_matched_integral_metrics.json').write_text(json.dumps(meta,indent=2)+'\n')
 rows=[]
 for case in curves:
  for part in ('primary','total'):
   e=metrics[case][part]['each_peak_normalized_percentage_points']
   rows.append({'case':case,'grid':'11x11','score':part,'MAE_pp':e['mae'],'RMSE_pp':e['rmse'],'peak_bias_percent':metrics[case][part]['peak_bias_percent']})
 with (OUT/'consistent_integral_11x11_cross_case_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 fig,axs=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
 fig.suptitle('Water230 · 11×11 · full Water230 σ₁₀₁ + matching 101 source · same integral dose convention as other material cases')
 for row,part in enumerate(('primary','total')):
  title='Primary continuous integral' if part=='primary' else 'Total = primary + secondary continuous integral'
  for name,y,color,ls in [('FLUKA',refs['water230'][part],'#222222','--'),('GPU',curves['water230'][part],'#187b67','-')]:
   axs[row,0].plot(X,y,color=color,ls=ls,lw=1.4,label=name)
   axs[row,1].plot(X,100*norm(y),color=color,ls=ls,lw=1.4,label=name)
  axs[row,0].set(xlim=(0,40),xlabel='Depth (cm)',ylabel='MeV/cm per incident proton',title=title+' · absolute')
  axs[row,1].set(xlim=(0,40),xlabel='Depth (cm)',ylabel='Percent of own peak',title=title+' · own peak normalized')
  axs[row,1].yaxis.set_major_formatter(PercentFormatter(100))
  for a in axs[row]:a.grid(alpha=.25);a.legend()
 fig.savefig(OUT/'water230_11x11_full_sigma101_matched_integral_idd.png',dpi=180)
 with PdfPages(OUT/'water230_11x11_full_sigma101_matched_integral_idd.pdf') as pdf:pdf.savefig(fig)
 plt.close(fig)
 print(json.dumps(metrics['water230'],indent=2));print(OUT/'water230_11x11_full_sigma101_matched_integral_idd.pdf')
 print('cross-case total:')
 for r in rows:
  if r['score']=='total':print(r['case'],f"{r['MAE_pp']:.4f}/{r['RMSE_pp']:.4f} pp")
if __name__=='__main__':main()
